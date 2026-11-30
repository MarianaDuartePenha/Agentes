# Agentes — Estudo Direcionado (PUC)

Este repositório reúne meus estudos direcionados dentro da **trilha de tecnologia da PUC**, no curso **Tic em Trilhas — Construção de Agentes Inteligentes com IA**.

O objetivo é acompanhar as aulas construindo, na prática, agentes que usam LLMs, ferramentas externas e orquestração de fluxo (LangChain/LangGraph), registrando a evolução módulo a módulo.

## Conteúdo

### Módulo 1 — Fundamentos de agentes

| Aula | Tema | Arquivo |
| --- | --- | --- |
| Aula 3 | Agente ReAct “na mão”: o modelo alterna Pensamento → Ação → Observação com ferramentas de cálculo, preço, idade e conversão de moeda | [`Aula_3.py`](Aula_3.py) |
| Aula 4 | Agente de pesquisa com **LangGraph + Tavily**: grafo com nós `llm` e `action`, `tool_calls` e busca na web para dados atuais | [`Aula_4.py`](Aula_4.py) |
| Aula 6 | **Planejador de viagens** com LangGraph, Tavily, memória (`InMemorySaver`) e revisão por feedback humano, com ferramentas de orçamento, clima, restaurantes e passagens | [`Aula_6.py`](Aula_6.py) |
| API | Serviço HTTP (FastAPI) que expõe o agente ReAct da Aula 3, pronto para deploy no Fly.io | [`api_react/`](api_react/) |

## Aula 6 — Planejador de viagens

O grafo implementa o ciclo completo com human-in-the-loop:

```text
START → query → search → tools → result → feedback
                                   ↑          │
                                   └ revision ┘
```

| Nó | Papel |
| --- | --- |
| `query` | Gera 5–8 buscas a partir do destino e das preferências |
| `search` | Executa as buscas na API Tavily |
| `tools` | **Ponto de extensão**: o modelo escolhe e executa as ferramentas extras |
| `result` | Compila pesquisa + ferramentas em um roteiro amigável |
| `feedback` | Mostra o plano e coleta a resposta do usuário |
| `revision` | Aplica os ajustes pedidos (até 3 revisões) |

Ferramentas novas, registradas em `TOOLS` e disponíveis para o agente:

- `calcular_orcamento(destino, dias, diaria)` — custo total com reserva de 15%;
- `ver_temperatura(destino)` — clima atual via Tavily;
- `sugerir_restaurantes(destino)` — restaurantes e pratos típicos;
- `preco_passagens(destino)` — estimativa de passagens de ida e volta.

Exemplo de execução:

```bash
python Aula_6.py --task "Monte um roteiro para Paris, incluindo orçamento total e sugestões de restaurantes."
python Aula_6.py --auto   # demonstra o loop de revisão sem digitar
python Aula_6.py --grafo  # imprime o grafo em Mermaid
```

## Aula 4 — Agente de pesquisa

1. `llm` — o modelo recebe o histórico e decide se responde ou pede uma ferramenta.
2. `action` — executa as ferramentas solicitadas (`TavilySearchResults`) e devolve `ToolMessage` ao modelo.
3. A aresta condicional repete o ciclo “modelo → ferramenta → modelo” até não haver mais ações pendentes.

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

pip install -r requirements.txt
```

Crie `.env` (nunca versione esse arquivo):

```dotenv
# Use OpenAI...
OPENAI_API_KEY=sk-...

# ...ou Gemini (se GEMINI_API_KEY existir, ele tem prioridade)
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-flash-lite-latest

# Busca na web
TAVILY_SEARCH_API=tvly-...
```

## Estrutura

```text
.
├── Aula_3.py            # agente ReAct com loop manual
├── Aula_4.py            # agente de pesquisa LangGraph + Tavily
├── Aula_6.py            # planejador de viagens com feedback humano + tools
├── requirements.txt     # dependências das aulas
├── .gitignore
└── api_react/           # API FastAPI do agente ReAct (deploy)
    ├── app.py
    ├── agent_api.py
    ├── requirements.txt
    ├── Dockerfile
    ├── fly.toml
    ├── .dockerignore
    └── README.md
```

## Observações

- Chaves de API ficam apenas no `.env`, que está no `.gitignore`.
- O código é didático: cada aula é um passo da trilha, não uma biblioteca final.
