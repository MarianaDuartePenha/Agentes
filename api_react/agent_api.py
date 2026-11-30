"""Núcleo do agente ReAct usado pela API.

As ferramentas são as mesmas da aula M1A3; a diferença é que a avaliação de
expressões usa ``ast`` em vez de ``eval`` para não executar código arbitrário
em um serviço público.
"""

from __future__ import annotations

import operator
import os
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from openai import OpenAI

GEMINI_BASE_URL = os.getenv(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

SYSTEM_PROMPT = """
Você é um agente que segue rigorosamente o ciclo ReAct: Pensamento, Ação, PAUSA, Observação e Resposta.

Regras:
1. Comece com uma linha curta iniciando por "Pensamento:".
2. Se precisar de uma ferramenta, escreva exatamente uma linha "Ação: nome: argumento" e, logo depois, "PAUSA". Pare imediatamente após PAUSA: não invente a Observação.
3. Quando o usuário enviar uma mensagem começando com "Observação:", forneça a resposta final em uma linha começando com "Resposta:".
4. Use apenas as ferramentas listadas abaixo. Nunca invente preços, taxas ou resultados.
5. Não escreva comentários extras, introduções ou despedidas.

Ferramentas disponíveis:

calcular:
Exemplo: calcular: 75.90 + 129.90
Executa uma expressão aritmética simples.

preco_prato:
Exemplo: preco_prato: Feijoada
Retorna o preço do prato informado.

calcular_idade:
Exemplo: calcular_idade: 1995
Calcula a faixa de idade a partir do ano de nascimento e do ano atual. Como só há o ano, informe que a idade exata depende de a pessoa já ter feito aniversário.

converter_moeda:
Exemplo: converter_moeda: 10 USD BRL 5.00
Converte um valor usando quatro campos separados por espaço: valor, moeda de origem, moeda de destino e taxa (unidades da moeda de destino por unidade da origem). Escreva a taxa decimal com ponto.

Exemplo de sessão:

Pergunta: Quanto custa uma Moqueca?
Pensamento: Vou consultar o preço da Moqueca.
Ação: preco_prato: Moqueca
PAUSA

Observação: Uma Moqueca custa R$ 89,90

Resposta: Uma Moqueca custa R$ 89,90
""".strip()

ACTION_RE = re.compile(
    r"^(?:Ação|Acao|Action)\s*:\s*(\w+)\s*:\s*(.+)$", re.IGNORECASE
)


def _safe_calculate(expression: str) -> float | int:
    """Avalia apenas expressões aritméticas, sem chamar funções ou nomes."""
    import ast

    node = ast.parse(expression.strip(), mode="eval").body
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def evaluate(item: ast.AST) -> float | int:
        if isinstance(item, ast.Constant) and isinstance(item.value, (int, float)):
            return item.value
        if isinstance(item, ast.BinOp) and type(item.op) in binary:
            return binary[type(item.op)](evaluate(item.left), evaluate(item.right))
        if isinstance(item, ast.UnaryOp) and type(item.op) in unary:
            return unary[type(item.op)](evaluate(item.operand))
        raise ValueError("A expressão deve conter apenas números e operadores aritméticos.")

    value = evaluate(node)
    if isinstance(value, complex):
        raise ValueError("Números complexos não são permitidos.")
    return value


def preco_prato(nome: str) -> str:
    precos = {
        "Feijoada": "Uma Feijoada custa R$ 75,90",
        "Moqueca": "Uma Moqueca custa R$ 89,90",
        "Picanha": "Uma Picanha custa R$ 129,90",
    }
    return precos.get(nome.strip(), "Prato não encontrado no cardápio")


def calcular_idade(ano_nascimento: str) -> str:
    ano = int(str(ano_nascimento).strip())
    ano_atual = date.today().year
    if ano < 1 or ano > ano_atual:
        raise ValueError("O ano de nascimento deve estar entre 1 e o ano atual.")
    idade = ano_atual - ano
    return (
        f"Em {ano_atual}, alguém nascido em {ano} tem {idade - 1} ou {idade} anos, "
        "dependendo de já ter feito aniversário."
    )


def converter_moeda(entrada: str) -> str:
    partes = entrada.split()
    if len(partes) != 4:
        raise ValueError("Use: valor moeda_origem moeda_destino taxa (ex.: 10 USD BRL 5.00).")

    valor_texto, origem, destino, taxa_texto = partes
    try:
        valor = Decimal(valor_texto.replace(",", "."))
        taxa = Decimal(taxa_texto.replace(",", "."))
    except InvalidOperation as exc:
        raise ValueError("O valor e a taxa devem ser números decimais válidos.") from exc

    if valor < 0 or taxa <= 0:
        raise ValueError("O valor não pode ser negativo e a taxa deve ser maior que zero.")

    convertido = (valor * taxa).quantize(Decimal("0.01"))
    return (
        f"{valor:.2f} {origem.upper()} = {convertido:.2f} {destino.upper()} "
        f"(taxa: 1 {origem.upper()} = {taxa:.2f} {destino.upper()})"
    ).replace(".", ",")


KNOWN_ACTIONS = {
    "calcular": _safe_calculate,
    "calculate": _safe_calculate,
    "preco_prato": preco_prato,
    "calcular_idade": calcular_idade,
    "converter_moeda": converter_moeda,
}


def make_client() -> OpenAI:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY não configurada.")
    return OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL, timeout=60, max_retries=1)


def _clean_output(text: str) -> str:
    text = (text or "").strip()
    text = text.strip("`")
    for marker in ("Pensamento:", "Ação:", "Acao:", "Resposta:"):
        index = text.find(marker)
        if index > 0:
            text = text[index:].strip()
            break
    return text


def _final_answer(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        match = re.match(r"^Resposta\s*:\s*(.*)$", line, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return " ".join(lines).strip()


class ReActAgent:
    def __init__(self, client: OpenAI, model: str = GEMINI_MODEL, max_turns: int = 6):
        self.client = client
        self.model = model
        self.max_turns = max_turns

    def ask(self, question: str) -> dict[str, Any]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        trace: list[dict[str, Any]] = []

        for turn in range(1, self.max_turns + 1):
            completion = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=messages,
            )
            output = _clean_output(completion.choices[0].message.content)
            messages.append({"role": "assistant", "content": output})
            step: dict[str, Any] = {"turn": turn, "output": output}

            actions = [
                match
                for line in output.splitlines()
                if (match := ACTION_RE.match(line.strip()))
            ]
            if not actions:
                step["final"] = True
                trace.append(step)
                return {"answer": _final_answer(output), "trace": trace}

            action, action_input = actions[0].groups()
            if action not in KNOWN_ACTIONS:
                raise ValueError(f"Ação desconhecida: {action}: {action_input}")

            observation = str(KNOWN_ACTIONS[action](action_input))
            step.update(
                {"action": action, "action_input": action_input, "observation": observation}
            )
            trace.append(step)
            messages.append({"role": "user", "content": f"Observação: {observation}"})

        raise RuntimeError(f"O agente não concluiu em {self.max_turns} turnos.")
