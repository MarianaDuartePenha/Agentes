"""API HTTP para o agente ReAct da aula M1A3.

Endpoints:
- GET  /        : informações básicas
- GET  /health  : status da configuração
- POST /ask     : executa o agente e devolve a resposta com o trace dos passos
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent_api import GEMINI_MODEL, ReActAgent, make_client

logger = logging.getLogger("agente-react")
agent: ReActAgent | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global agent
    try:
        agent = ReActAgent(make_client())
    except Exception as exc:  # a API sobe mesmo sem a chave para mostrar /health
        logger.error("Não foi possível configurar o modelo: %s", exc)
        agent = None
    yield
    agent = None


app = FastAPI(
    title="Agente ReAct — M1A3",
    description="Agente ReAct com ferramentas de cálculo, cardápio, idade e câmbio.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    question: str
    answer: str
    turns: int
    trace: list[dict]


@app.get("/")
def root() -> dict:
    return {
        "service": "agente-react-m1a3",
        "docs": "/docs",
        "health": "/health",
        "ask": "POST /ask",
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": GEMINI_MODEL,
        "model_configured": agent is not None or bool(os.getenv("GEMINI_API_KEY")),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if agent is None:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY não configurada.")

    try:
        result = agent.ask(request.question)
    except Exception as exc:
        logger.exception("Falha ao processar a pergunta")
        raise HTTPException(status_code=502, detail=f"Falha ao consultar o modelo: {exc}") from exc

    return AskResponse(
        question=request.question,
        answer=result["answer"],
        turns=len(result["trace"]),
        trace=result["trace"],
    )
