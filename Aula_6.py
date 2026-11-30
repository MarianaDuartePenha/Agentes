"""M1A7 - Planejador de viagens inteligente (LangGraph + Tavily).

Fluxo do grafo:

    START -> query -> search -> tools -> result -> feedback
                                        ^            |
                                        |            v
                                     revision <------+

- `query`    gera as buscas com base no destino e nas preferencias;
- `search`   executa as buscas na API Tavily;
- `tools`    NOVO: o modelo escolhe e executa as ferramentas extras
             (orcamento, temperatura, restaurantes, passagens);
- `result`   monta o roteiro personalizado;
- `feedback` pergunta ao usuario se o plano esta bom;
- `revision` aplica os ajustes pedidos e volta para o feedback.

Alem do material original, este script:
- funciona com OpenAI ou com Gemini (gratuito), via GEMINI_API_KEY;
- aceita modo automatico (`--auto`) para demonstrar o loop sem digitar;
- imprime o grafo em Mermaid em vez de usar IPython/Graphviz.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import List, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from tavily import TavilyClient

load_dotenv(Path(__file__).with_name(".env"))
load_dotenv()

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Configuracao de modelo e busca
# ---------------------------------------------------------------------------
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

    from langchain_openai import ChatOpenAI

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Defina GEMINI_API_KEY ou OPENAI_API_KEY no arquivo .env.")
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)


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


tavily_client = TavilyClient(api_key=get_tavily_key()) if get_tavily_key() else None


def _tavily_search(query: str, max_results: int = 3, include_answer: bool = False):
    if tavily_client is None:
        raise RuntimeError("TAVILY_SEARCH_API nao configurada no .env.")
    return tavily_client.search(
        query=query, max_results=max_results, include_answer=include_answer
    )


def _resumo(data, limite: int = 3, chars: int = 260) -> str:
    linhas = []
    for item in (data.get("results") or [])[:limite]:
        titulo = (item.get("title") or "").strip()
        conteudo = " ".join((item.get("content") or "").split())[:chars]
        linhas.append(f"- {titulo}: {conteudo}")
    return "\n".join(linhas) or "Nenhum resultado encontrado."


# ---------------------------------------------------------------------------
# Ferramentas novas (tools)
# ---------------------------------------------------------------------------
def _numero(valor):
    """Aceita 4, "4", "4 dias", "R$ 1.200,50" e devolve float."""
    if isinstance(valor, (int, float)):
        return float(valor)
    achado = re.search(r"[\d.,]+", str(valor))
    if not achado:
        return None
    texto_num = achado.group(0)
    if "," in texto_num and "." in texto_num:
        texto_num = texto_num.replace(".", "").replace(",", ".")
    else:
        texto_num = texto_num.replace(",", ".")
    try:
        return float(texto_num)
    except ValueError:
        return None


@tool
def calcular_orcamento(destino: str, dias: int, diaria: float) -> str:
    """Calcula o orcamento total estimado de uma viagem.

    Args:
        destino: cidade ou pais de destino.
        dias: quantidade de dias da viagem.
        diaria: gasto medio por dia em reais (hospedagem + comida + transporte local).
    """
    dias = _numero(dias)
    diaria = _numero(diaria)
    if dias is None or diaria is None or dias <= 0 or diaria <= 0:
        return "Dias e diaria precisam ser números maiores que zero."

    base = dias * diaria
    reserva = base * 0.15
    total = base + reserva
    return (
        f"Orcamento para {destino}:\n"
        f"- {dias:.0f} dias x R$ {diaria:,.2f}/dia = R$ {base:,.2f}\n"
        f"- Reserva de emergencia (15%) = R$ {reserva:,.2f}\n"
        f"- Total sugerido = R$ {total:,.2f}"
    ).replace(",", "X").replace(".", ",").replace("X", ".")


@tool
def ver_temperatura(destino: str) -> str:
    """Consulta a previsao do tempo e a temperatura atual de um destino.

    Args:
        destino: cidade ou pais de destino.
    """
    data = _tavily_search(
        f"previsao do tempo e temperatura agora em {destino}", max_results=2, include_answer=True
    )
    if data.get("answer"):
        return f"Clima em {destino}: {data['answer']}"
    return f"Clima em {destino}:\n{_resumo(data, limite=2)}"


@tool
def sugerir_restaurantes(destino: str) -> str:
    """Sugere restaurantes e pratos tipicos de um destino.

    Args:
        destino: cidade ou pais de destino.
    """
    data = _tavily_search(
        f"melhores restaurantes e pratos tipicos em {destino}", max_results=3
    )
    return f"Restaurantes em {destino}:\n{_resumo(data)}"


@tool
def preco_passagens(destino: str) -> str:
    """Estima o preco de passagens aereas de ida e volta para um destino.

    Args:
        destino: cidade ou pais de destino.
    """
    data = _tavily_search(
        f"passagens aereas ida e volta saindo do Brasil para {destino} preco medio",
        max_results=3,
    )
    return f"Passagens para {destino}:\n{_resumo(data)}"


TOOLS = [calcular_orcamento, ver_temperatura, sugerir_restaurantes, preco_passagens]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


# ---------------------------------------------------------------------------
# Estado e prompts
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    task: str
    queries: List[str]
    draft: List[str]
    tool_results: List[str]
    result: str
    user_feedback: str
    revision_count: int


QUERY_MAKER_PROMPT = """
Você é um especialista em planejamento de viagens.
Você receberá um destino de viagem e deverá montar uma lista de queries para buscar informações
sobre atividades no destino com base no interesse do usuário.

Gere uma lista de 5 a 8 queries específicas e relevantes para buscar informações sobre:
- Atividades relacionadas aos interesses do usuário
- Locais específicos para essas atividades
- Melhores épocas para visitar
- Informações práticas (preços, horários, etc.)

Retorne apenas as queries, uma por linha, sem numeração.
"""

TOOLS_PROMPT = """
Você é um planejador de viagens que decide quais ferramentas usar.

Leia o pedido do usuário e chame as ferramentas disponíveis que ajudam a respondê-lo:
- calcular_orcamento: quando o pedido cita orçamento, custo ou quanto vai gastar.
  Se o usuário não disser quantidade de dias, use 4; se não disser diária, use 600.
- ver_temperatura: quando o pedido cita clima, tempo, temperatura ou época da viagem.
- sugerir_restaurantes: quando o pedido cita restaurantes, comida ou gastronomia.
- preco_passagens: quando o pedido cita passagens, voos ou como chegar.

Chame várias ferramentas na mesma resposta quando fizer sentido.
Use somente os dados retornados pelas ferramentas; nunca invente valores.
Se o pedido não precisar de nenhuma ferramenta, responda sem chamar nenhuma.
"""

RESULT_PROMPT = """
Você é um especialista em planejamento de viagens.

Com base nas informações coletadas, gere um planejamento de viagem completo e personalizado.
Torne o texto amigável, cativante e envolvente.

Estruture o resultado com:
1. INTRODUÇÃO - Resumo do destino e interesses
2. ATIVIDADES PRINCIPAIS - Baseadas nos interesses do usuário
3. LOCAIS RECOMENDADOS - Específicos para as atividades
4. DICAS PRÁTICAS - Inclua clima, restaurantes, passagens e orçamento quando disponíveis
5. CRONOGRAMA SUGERIDO - Organização da viagem dia a dia

Informações coletadas na pesquisa:
{draft}

Dados das ferramentas (orçamento, clima, restaurantes, passagens):
{tool_results}

Interesses do usuário: {task}

IMPORTANTE: se `calcular_orcamento` retornou um total, use exatamente esses valores
(não invente outro orçamento) e mantenha o cronograma com o mesmo número de dias.
Se `ver_temperatura` retornou dados, cite-os em vez de estimar o clima.

Gere um planejamento completo e detalhado:
"""

REVISION_PROMPT = """
Você é um especialista em planejamento de viagens.

O usuário forneceu feedback sobre um planejamento de viagem. Revise e melhore o planejamento
com base no feedback, usando também as informações coletadas durante a pesquisa.

PLANEJAMENTO ATUAL:
{current_result}

FEEDBACK DO USUÁRIO:
{user_feedback}

INTERESSES ORIGINAIS DO USUÁRIO:
{task}

INFORMAÇÕES COLETADAS NA PESQUISA:
{draft}

DADOS DAS FERRAMENTAS (orçamento, clima, restaurantes, passagens):
{tool_results}

Revise o planejamento considerando o feedback e as informações disponíveis.
Mantenha a estrutura organizada e faça as modificações necessárias.
Se já existe um orçamento calculado por ferramenta, preserve os valores e apenas
ajuste o que o feedback pedir (por exemplo, acrescente os dias extras ao total).

Gere um planejamento revisado e melhorado:
"""


class Queries(BaseModel):
    queries: List[str]


model = None  # criado sob demanda em run_travel_planner (permite --help sem chaves)


# ---------------------------------------------------------------------------
# Nos do grafo
# ---------------------------------------------------------------------------
def query_node(state: AgentState):
    """Gera as buscas a partir do destino e das preferencias."""
    messages = [
        SystemMessage(content=QUERY_MAKER_PROMPT),
        HumanMessage(content=state["task"]),
    ]
    try:
        response = model.with_structured_output(Queries).invoke(messages)
        queries = response.queries
    except Exception as exc:  # fallback para modelos sem structured output
        print(f"⚠️  structured output falhou ({exc}); usando texto livre.")
        raw = texto(model.invoke(messages))
        queries = [
            line.strip(" -•\t")
            for line in raw.splitlines()
            if line.strip(" -•\t")
        ][:8]
    return {"queries": [q for q in queries if q][:8]}


def search_node(state: AgentState):
    """Executa as queries na API Tavily."""
    draft = list(state.get("draft") or [])
    for q in state.get("queries") or []:
        try:
            response = _tavily_search(q, max_results=3)
            for r in response.get("results", []):
                if r.get("content"):
                    draft.append(r["content"])
        except Exception as exc:
            print(f"Erro na busca '{q}': {exc}")
    return {"draft": draft}


def tools_node(state: AgentState):
    """Deixa o modelo escolher e executar as ferramentas extras."""
    messages = [
        SystemMessage(content=TOOLS_PROMPT),
        HumanMessage(content=state["task"]),
    ]
    response = model.bind_tools(TOOLS).invoke(messages)
    outputs = []

    for call in getattr(response, "tool_calls", None) or []:
        nome = call.get("name")
        ferramenta = TOOLS_BY_NAME.get(nome)
        print(f"🛠️  ferramenta: {nome} {call.get('args')}")
        if ferramenta is None:
            outputs.append(f"[{nome}] ferramenta desconhecida")
            continue
        try:
            outputs.append(f"[{nome}] {ferramenta.invoke(call.get('args') or {})}")
        except Exception as exc:
            outputs.append(f"[{nome}] erro ao executar: {exc}")

    if not outputs:
        print("🛠️  nenhuma ferramenta foi necessaria")
        outputs.append("Nenhuma ferramenta adicional foi necessária.")

    return {
        "tool_results": outputs,
        "draft": list(state.get("draft") or []) + outputs,
    }


def generate_result_node(state: AgentState):
    """Monta o roteiro a partir da pesquisa + ferramentas."""
    messages = [
        SystemMessage(
            content=RESULT_PROMPT.format(
                draft="\n\n".join(state.get("draft") or []),
                tool_results="\n\n".join(state.get("tool_results") or []),
                task=state["task"],
            )
        ),
        HumanMessage(content=f"Meu destino e interesses: {state['task']}"),
    ]
    return {"result": texto(model.invoke(messages))}


class FeedbackProvider:
    """Fonte de feedback: lista pre-definida (testes) ou input do usuario."""

    def __init__(self, respostas=None):
        self.respostas = list(respostas or [])

    def __call__(self) -> str:
        if self.respostas:
            valor = self.respostas.pop(0)
            print(f"\nSua resposta: {valor}")
            return valor.strip()
        return input("\nSua resposta: ").strip()


feedback_provider = FeedbackProvider()


def user_feedback_node(state: AgentState):
    """Mostra o plano e coleta o feedback do usuario."""
    print("\n" + "=" * 60)
    print("🎯 SEU PLANO DE VIAGEM:")
    print("=" * 60)
    print(state["result"])
    print("=" * 60)
    print("\n💬 Você gostaria de fazer alguma alteração no plano?")
    print("1. Digite suas sugestões de mudança")
    print("2. Digite 'ok' ou 'perfeito' para finalizar")
    print("3. Digite 'sair' para encerrar")

    feedback = feedback_provider()
    revisoes = state.get("revision_count", 0)

    if feedback.lower() in ["ok", "perfeito", "finalizar", "done"]:
        return {"user_feedback": "Aprovado", "revision_count": revisoes}
    if feedback.lower() in ["sair", "exit", "quit"]:
        return {"user_feedback": "Sair", "revision_count": revisoes}
    return {"user_feedback": feedback, "revision_count": revisoes + 1}


def revision_node(state: AgentState):
    """Aplica o feedback e gera uma nova versao do plano."""
    if state["user_feedback"] in ["Aprovado", "Sair"]:
        return {"result": state["result"]}

    messages = [
        SystemMessage(
            content=REVISION_PROMPT.format(
                current_result=state["result"],
                user_feedback=state["user_feedback"],
                task=state["task"],
                draft="\n\n".join(state.get("draft") or []),
                tool_results="\n\n".join(state.get("tool_results") or []),
            )
        ),
        HumanMessage(
            content="Revise o planejamento com base no feedback e nas informações disponíveis."
        ),
    ]
    return {"result": texto(model.invoke(messages))}


def should_continue(state: AgentState):
    """Decide se o loop de feedback continua ou termina."""
    if state["user_feedback"] in ["Sair", "Aprovado"]:
        return "end"
    if state.get("revision_count", 0) >= 3:
        print("\n⚠️  Limite de 3 revisões atingido. Finalizando...")
        return "end"
    return "feedback"


# ---------------------------------------------------------------------------
# Montagem do grafo
# ---------------------------------------------------------------------------
builder = StateGraph(AgentState)
builder.add_node("query", query_node)
builder.add_node("search", search_node)
builder.add_node("tools", tools_node)
builder.add_node("result", generate_result_node)
builder.add_node("feedback", user_feedback_node)
builder.add_node("revision", revision_node)

builder.add_edge(START, "query")
builder.add_edge("query", "search")
builder.add_edge("search", "tools")      # <- ponto de insercao das novas tools
builder.add_edge("tools", "result")
builder.add_edge("result", "feedback")
builder.add_conditional_edges(
    "feedback",
    should_continue,
    {"feedback": "revision", "end": END},
)
builder.add_edge("revision", "feedback")

graph = builder.compile(checkpointer=InMemorySaver())


def run_travel_planner(task: str, thread_id: str = "1"):
    global model
    if model is None:
        model = build_model()

    print("\n🚀 Travel Planner com Human-in-the-Loop")
    print("=" * 50)
    print(f"Pedido: {task}")

    initial_state = {
        "task": task,
        "draft": [],
        "queries": [],
        "tool_results": [],
        "result": "",
        "user_feedback": "",
        "revision_count": 0,
    }
    config = {"configurable": {"thread_id": thread_id}}

    final = None
    for step in graph.stream(initial_state, config=config):
        if "query" in step:
            print(f"🔍 {len(step['query']['queries'])} queries geradas")
        elif "search" in step:
            print(f"📚 {len(step['search']['draft'])} trechos coletados")
        elif "tools" in step:
            print(f"🛠️  {len(step['tools']['tool_results'])} resultados de ferramentas")
        elif "result" in step:
            print("✅ Plano gerado!")
        elif "feedback" in step:
            fb = step["feedback"]["user_feedback"]
            if fb == "Aprovado":
                print("\n🎉 Plano aprovado! Obrigado por usar o Travel Planner!")
            elif fb == "Sair":
                print("\n👋 Obrigado por usar o Travel Planner!")
            else:
                print(f"🔄 Revisão #{step['feedback']['revision_count']} solicitada...")
        elif "revision" in step:
            print("✅ Plano revisado com base no seu feedback.")
        final = step

    return final


def main():
    parser = argparse.ArgumentParser(description="Planejador de viagens M1A7")
    parser.add_argument(
        "--task",
        default="Quero viajar para o Japão, gosto de surfar, esportes radicais e cerveja.",
        help="destino e preferencias do usuario",
    )
    parser.add_argument(
        "--auto",
        nargs="*",
        default=None,
        metavar="FEEDBACK",
        help="roda sem digitar; os valores viram as respostas do usuario",
    )
    parser.add_argument("--grafo", action="store_true", help="imprime o grafo em Mermaid")
    args = parser.parse_args()

    global feedback_provider
    if args.auto is not None:
        feedback_provider = FeedbackProvider(args.auto or ["Inclua um dia extra para locais históricos.", "ok"])

    if args.grafo:
        print(graph.get_graph().draw_mermaid())

    run_travel_planner(args.task)


if __name__ == "__main__":
    main()
