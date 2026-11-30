"""M1A4 - Agentes de Pesquisa com LangGraph + Tavily.

Versao em script do notebook M1A4.ipynb.
"""

import operator
import os
import sys
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

load_dotenv(Path(__file__).with_name(".env"))
load_dotenv()

# Evita UnicodeEncodeError no console do Windows (cp1252) ao imprimir emojis.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def get_tavily_key():
    return os.getenv("TAVILY_SEARCH_API") or os.getenv("TAVILY_API_KEY")


def build_model():
    """Usa Gemini (gratuito) quando GEMINI_API_KEY existe; senao, OpenAI."""
    provider = os.getenv("MODEL_PROVIDER", "").lower()
    gemini_key = os.getenv("GEMINI_API_KEY")

    if gemini_key and provider != "openai":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
            api_key=gemini_key,
            temperature=0,
        )

    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


def texto(message):
    """Alguns modelos devolvem o conteudo como lista de blocos."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


tool = TavilySearchResults(max_results=3, tavily_api_key=get_tavily_key())


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


class Agent:
    def __init__(self, model, tools, system=""):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_openai)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges(
            "llm",
            self.exists_action,
            {True: "action", False: END},
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile()
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def exists_action(self, state: AgentState):
        result = state["messages"][-1]
        return len(result.tool_calls) > 0

    def call_openai(self, state: AgentState):
        messages = state["messages"]
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {"messages": [message]}

    def take_action(self, state: AgentState):
        tool_calls = state["messages"][-1].tool_calls
        results = []
        for t in tool_calls:
            print(f"Chamando: {t}")
            if t["name"] not in self.tools:  # verificar nome de ferramenta incorreto do LLM
                print("\n ....nome de ferramenta incorreto....")
                result = "nome de ferramenta incorreto, tente novamente"  # instruir LLM a tentar novamente
            else:
                args = self._normalizar_args(t["args"])
                try:
                    result = self.tools[t["name"]].invoke(args)
                except Exception as exc:  # args invalidos: devolve o erro para o LLM corrigir
                    print(f"\n ....erro na ferramenta: {exc}....")
                    result = f"erro ao executar a ferramenta: {exc}"
            results.append(
                ToolMessage(tool_call_id=t["id"], name=t["name"], content=str(result))
            )
        print("De volta ao modelo!")
        return {"messages": results}

    @staticmethod
    def _normalizar_args(args):
        """Corrige `queries` (lista) quando a ferramenta espera `query` (texto)."""
        if "query" not in args and "queries" in args:
            queries = args["queries"]
            if isinstance(queries, (list, tuple)):
                queries = " ".join(str(q) for q in queries)
            return {"query": queries}
        return args


prompt = """Você é um assistente de pesquisa inteligente. Use o motor de busca para procurar informações. \
Você pode fazer múltiplas chamadas (juntas ou em sequência). \
Só procure informações quando tiver certeza do que quer. \
Se precisar procurar algumas informações antes de fazer uma pergunta de acompanhamento, você pode fazer isso!
"""


def exemplo_1(abot):
    messages = [HumanMessage(content="Qual é o clima no Rio de Janeiro?")]
    result = abot.graph.invoke({"messages": messages})
    print("Resultado completo:")
    print(result)
    print("\nResposta final:")
    print(texto(result["messages"][-1]))


def exemplo_2(model, tool):
    query = (
        "Quem ganhou a Copa do Mundo de 2022? Qual é o PIB desse país? "
        "Responda cada pergunta."
    )
    messages = [HumanMessage(content=query)]
    abot = Agent(model, [tool], system=prompt)
    result = abot.graph.invoke({"messages": messages})
    print(texto(result["messages"][-1]))
    return abot


def exemplo_3(abot):
    perguntas = [
        "Qual a capital do Canadá?",
        "Quem ganhou a Copa do Mundo de 2014?",
    ]

    for pergunta in perguntas:
        print(f"\nPergunta: {pergunta}")
        resultado = abot.graph.invoke({"messages": [HumanMessage(content=pergunta)]})
        print("Resposta:")
        print(texto(resultado["messages"][-1]))


def main():
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Defina OPENAI_API_KEY ou GEMINI_API_KEY no arquivo .env.")
    if not get_tavily_key():
        raise RuntimeError(
            "Defina TAVILY_SEARCH_API (ou TAVILY_API_KEY) no arquivo .env."
        )

    model = build_model()
    abot = Agent(model, [tool], system=prompt)

    print("=" * 60)
    print("Exemplo 1 — Pergunta única com uma chamada de ferramenta")
    print("=" * 60)
    exemplo_1(abot)

    print("\n" + "=" * 60)
    print("Exemplo 2 — Perguntas encadeadas e múltiplas buscas")
    print("=" * 60)
    abot = exemplo_2(model, tool)

    print("\n" + "=" * 60)
    print("Exemplo 3 — Lista de perguntas")
    print("=" * 60)
    exemplo_3(abot)


if __name__ == "__main__":
    main()
