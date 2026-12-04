# Agentes - estudos da PUC

Repositório onde estou guardando os exercícios e testes que fiz na trilha de tecnologia da PUC (TIC em Trilhas - Construção de Agentes Inteligentes com IA).

A ideia aqui é ir registrando o que fui aprendendo módulo a módulo: agente ReAct, uso de ferramentas, LangGraph, busca na web, etc.

## O que tem até agora

### Módulo 1

| Aula | O que foi feito | Arquivo |
| --- | --- | --- |
| Aula 3 | Agente ReAct "na mão" (loop de pensamento/ação/observação) com ferramentas simples (cálculo, preço, idade, conversão) | [`Aula_3.py`](Aula_3.py) |
| Aula 4 | Agente com LangGraph + Tavily para pesquisar na web quando precisa de dado atual | [`Aula_4.py`](Aula_4.py) |
| Aula 6 | Planejador de viagens com LangGraph, Tavily, memória e revisão com feedback humano | [`Aula_6.py`](Aula_6.py) |
| API | Versão em FastAPI do agente da Aula 3 (pasta `api_react`) | [`api_react/`](api_react/) |

## Aula 6 (planejador de viagens)

Nessa aula eu montei um grafo com revisão humana no final:

```text
START -> query -> search -> tools -> result -> feedback
                                      ^          |
                                      | revision |
```

- `query`: monta as buscas
- `search`: roda as buscas no Tavily
- `tools`: chama ferramentas extras (orçamento, clima, restaurantes, passagens)
- `result`: junta tudo num roteiro
- `feedback`: pede ok/ajuste
- `revision`: aplica o ajuste pedido

Ferramentas usadas no `tools`:
- `calcular_orcamento(destino, dias, diaria)`
- `ver_temperatura(destino)`
- `sugerir_restaurantes(destino)`
- `preco_passagens(destino)`

Como rodar:

```bash
python Aula_6.py --task "Monte um roteiro para Paris, incluindo orçamento total e sugestões de restaurantes."
python Aula_6.py --auto
python Aula_6.py --grafo
```

## Aula 4 (pesquisa com LangGraph)

Fluxo básico:
1. o modelo decide se responde ou chama ferramenta
2. o nó de ação executa a busca (Tavily)
3. volta para o modelo até terminar

## Como configurar

Precisa de Python 3.10+ e das chaves no `.env` (não versionar).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

Exemplo de `.env` (tem um `.env.example` na pasta):

```dotenv
OPENAI_API_KEY=...
# ou
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-flash-lite-latest

TAVILY_SEARCH_API=...
```

## Pastas/arquivos

```text
.
├── Aula_3.py
├── Aula_4.py
├── Aula_6.py
├── requirements.txt
├── .env.example
└── api_react/
```

Obs.: os arquivos `.env` ficam só localmente (gitignore).  
