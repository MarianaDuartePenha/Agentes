import re
from datetime import date
from decimal import Decimal, InvalidOperation

from dotenv import load_dotenv
from openai import OpenAI


client = None

prompt = """
Você executa em um ciclo de Pensamento, Ação, PAUSA, Observação.
Use uma ação quando precisar de um cálculo, do preço de um prato, da idade
ou de uma conversão de moeda. Depois da ação, retorne PAUSA. Com a Observação,
forneça a Resposta final.

Ações disponíveis:

calcular:
Exemplo: calcular: 4 * 7 / 3

preco_prato:
Exemplo: preco_prato: Feijoada

calcular_idade:
Exemplo: calcular_idade: 1995
Como só há o ano de nascimento, informe que a idade exata depende de a pessoa
já ter feito aniversário neste ano.

converter_moeda:
Exemplo: converter_moeda: 10 USD BRL 5.00
Use quatro campos separados por espaço: valor, moeda de origem, moeda de
destino e taxa. A taxa representa unidades da moeda de destino por unidade
da moeda de origem.
""".strip()


class Agent:
    def __init__(self, system=""):
        self.messages = []
        if system:
            self.messages.append({"role": "system", "content": system})

    def __call__(self, message):
        self.messages.append({"role": "user", "content": message})
        result = self.execute()
        self.messages.append({"role": "assistant", "content": result})
        return result

    def execute(self):
        if client is None:
            raise RuntimeError("O cliente da OpenAI ainda não foi configurado.")

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=self.messages,
        )
        return completion.choices[0].message.content


def calculate(formula):
    return eval(formula)


def preco_prato(nome):
    precos = {
        "Feijoada": "Uma Feijoada custa R$ 75,90",
        "Moqueca": "Uma Moqueca custa R$ 89,90",
        "Picanha": "Uma Picanha custa R$ 129,90",
    }
    return precos.get(nome, "Prato não encontrado no cardápio")


def calcular_idade(ano_nascimento):
    ano_nascimento = int(str(ano_nascimento).strip())
    ano_atual = date.today().year
    if ano_nascimento < 1 or ano_nascimento > ano_atual:
        raise ValueError("O ano de nascimento deve estar entre 1 e o ano atual.")

    idade = ano_atual - ano_nascimento
    return (
        f"Em {ano_atual}, alguém nascido em {ano_nascimento} tem "
        f"{idade - 1} ou {idade} anos, dependendo de já ter feito aniversário."
    )


def converter_moeda(entrada):
    partes = entrada.split()
    if len(partes) != 4:
        raise ValueError(
            "Use: valor moeda_origem moeda_destino taxa "
            "(ex.: 10 USD BRL 5.00)."
        )

    valor_texto, moeda_origem, moeda_destino, taxa_texto = partes
    try:
        valor = Decimal(valor_texto.replace(",", "."))
        taxa = Decimal(taxa_texto.replace(",", "."))
    except InvalidOperation as exc:
        raise ValueError("O valor e a taxa devem ser números decimais válidos.") from exc

    if valor < 0 or taxa <= 0:
        raise ValueError("O valor não pode ser negativo e a taxa deve ser maior que zero.")

    convertido = (valor * taxa).quantize(Decimal("0.01"))
    valor_formatado = f"{valor:.2f}".replace(".", ",")
    convertido_formatado = f"{convertido:.2f}".replace(".", ",")
    taxa_formatada = f"{taxa:.2f}".replace(".", ",")
    moeda_origem = moeda_origem.upper()
    moeda_destino = moeda_destino.upper()
    return (
        f"{valor_formatado} {moeda_origem} = {convertido_formatado} "
        f"{moeda_destino} (taxa: 1 {moeda_origem} = "
        f"{taxa_formatada} {moeda_destino})"
    )


known_actions = {
    "calculate": calculate,
    "calcular": calculate,
    "preco_prato": preco_prato,
    "calcular_idade": calcular_idade,
    "converter_moeda": converter_moeda,
}

action_re = re.compile(r"^Ação: (\w+): (.*)$")


def query(question, max_turns=5):
    bot = Agent(prompt)
    next_prompt = question

    for _ in range(max_turns):
        result = bot(next_prompt)
        print(result)
        actions = [
            match
            for line in result.splitlines()
            if (match := action_re.match(line))
        ]

        if not actions:
            return result

        action, action_input = actions[0].groups()
        if action not in known_actions:
            raise ValueError(f"Ação desconhecida: {action}: {action_input}")

        print(f" -- executando {action} {action_input}")
        observation = known_actions[action](action_input)
        print("Observação:", observation)
        next_prompt = f"Observação: {observation}"

    raise RuntimeError(f"O agente não concluiu em {max_turns} turnos.")


def main():
    global client
    load_dotenv()
    client = OpenAI()

    query("Quantos anos tem alguém que nasceu em 1995?")
    query("Quanto é 10 dólares em reais, considerando que 1 USD = 5,00 BRL?")


if __name__ == "__main__":
    main()
