# api_react — API do agente ReAct (M1A3)

Serviço HTTP em FastAPI que expõe o agente ReAct da Aula 3 (`Aula_3.py`) com as mesmas ferramentas: cálculo, preço de prato, idade e conversão de moeda.

O código usa o endpoint compatível com OpenAI do Google Gemini, então a variável necessária é `GEMINI_API_KEY` (e, opcionalmente, `GEMINI_MODEL`).

## Endpoints

| Método | Rota | Descrição |
| --- | --- | --- |
| GET | `/` | Informações básicas do serviço |
| GET | `/health` | Status e modelo configurado |
| POST | `/ask` | Executa o agente e devolve resposta + trace dos passos |

## Rodar localmente

```bash
pip install -r requirements.txt
set GEMINI_API_KEY=...        # Windows (cmd)
uvicorn app:app --reload --port 8080
```

Documentação interativa: http://localhost:8080/docs

Exemplo:

```bash
curl -X POST http://localhost:8080/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\": \"Quanto é 10 dólares em reais, considerando 1 USD = 5,00 BRL?\"}"
```

## Deploy (Fly.io)

```bash
fly deploy
fly secrets set GEMINI_API_KEY=...
```

Os arquivos `Dockerfile`, `fly.toml` e `.dockerignore` são autocontidos: o diretório desta pasta é o contexto de build.
