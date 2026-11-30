# Agentes — Estudo Direcionado (PUC)

Este repositório reúne meus estudos direcionados dentro da **trilha de tecnologia da PUC**, no curso **Tic em Trilhas — Construção de Agentes Inteligentes com IA**.

O objetivo é acompanhar as aulas construindo, na prática, agentes que usam LLMs, ferramentas externas e orquestração de fluxo (LangChain/LangGraph), registrando a evolução módulo a módulo.

## Conteúdo

### Módulo 1 — Fundamentos de agentes

| Aula | Tema | Arquivo |
| --- | --- | --- |
| Aula 3 | Agente ReAct “na mão”: o modelo alterna Pensamento → Ação → Observação usando ferramentas de cálculo, preço, idade e conversão de moeda | [`Modulo_1/Aula_3.py`](Modulo_1/Aula_3.py) |
| Aula 4 | Agente de pesquisa com **LangGraph + Tavily**: grafo com nós `llm` e `action`, `tool_calls` e busca na web para responder perguntas com dados atuais | [`Modulo_1/Aula_4.py`](Modulo_1/Aula_4.py) |

O notebook original da Aula 4 (`M1A4.ipynb`) foi convertido para script (`Aula_4.py`) para facilitar a execução direta no terminal.

## Como funciona a Aula 4

O agente implementa o padrão ReAct com um grafo de estados do LangGraph:

1. `llm` — o modelo recebe o histórico e decide se responde ou pede uma ferramenta.
2. `action` — executa as ferramentas solicitadas (`TavilySearchResults`) e devolve `ToolMessage` ao modelo.
3. A aresta condicional repete o ciclo “modelo → ferramenta → modelo” até não haver mais ações pendentes.

O script roda três exemplos:

- clima atual de uma cidade;
- pergunta encadeada (campeão da Copa de 2022 + PIB do país);
- lista de perguntas independentes.

## Requisitos

- Python 3.10+
- Chave da OpenAI **ou** chave do Google Gemini (gratuita)
- Chave da [Tavily](https://app.tavily.com) para a busca na web

## Configuração

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r Modulo_1/requirements.txt
```

Crie `Modulo_1/.env` (nunca versione esse arquivo):

```dotenv
# Use OpenAI...
OPENAI_API_KEY=sk-...

# ...ou Gemini (se GEMINI_API_KEY existir, ele tem prioridade)
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-flash-lite-latest

# Busca na web
TAVILY_SEARCH_API=tvly-...
```

## Execução

```bash
# Aula 4 — agente de pesquisa
python Modulo_1/Aula_4.py

# Aula 3 — agente ReAct manual
python Modulo_1/Aula_3.py
```

## Estrutura

```text
.
├── Modulo_1/
│   ├── Aula_3.py          # agente ReAct com loop manual
│   ├── Aula_4.py          # agente de pesquisa LangGraph + Tavily
│   ├── requirements.txt   # dependências das aulas
│   └── .gitignore
└── README.md
```

## Observações

- Chaves de API ficam apenas no `.env`, que está no `.gitignore`.
- O código é didático: cada aula é um passo da trilha, não uma biblioteca final.
