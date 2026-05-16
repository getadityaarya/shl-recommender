"""
main.py
-------
FastAPI service exposing:
  GET  /health  — readiness check
  POST /chat    — stateless conversational agent

Run locally:
    uvicorn main:app --host 0.0.0.0 --port 8000

Environment variables:
    GEMINI_API_KEY   — required, your Google AI Studio key
    CATALOG_PATH     — optional, path to catalog.json (default: catalog.json)
"""

import os
import time
import logging
from typing import Optional

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from agent import SHLAgent

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("shl-recommender")

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for recommending SHL Individual Test Solutions.",
    version="1.0.0",
)

# Lazy-load agent so cold start doesn't block health checks
_agent: Optional[SHLAgent] = None


def get_agent() -> SHLAgent:
    global _agent
    if _agent is None:
        catalog_path = os.environ.get("CATALOG_PATH", "catalog.json")
        _agent = SHLAgent(catalog_path=catalog_path)
        logger.info("Agent initialized.")
    return _agent


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        if v not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        return v


class ChatRequest(BaseModel):
    messages: list[Message]

    @field_validator("messages")
    @classmethod
    def messages_not_empty(cls, v: list) -> list:
        if not v:
            raise ValueError("messages list cannot be empty")
        # Cap at 16 messages (8 turns × 2) to stay within limits
        return v[-16:]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Readiness check. Returns 200 OK when service is ready."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Stateless conversational endpoint.
    The full conversation history must be included in every request.
    """
    start = time.time()

    try:
        agent = get_agent()
        messages = [m.model_dump() for m in request.messages]

        result = agent.chat(messages)

        elapsed = time.time() - start
        logger.info(
            "chat completed in %.2fs | intent_messages=%d | recs=%d",
            elapsed,
            len(messages),
            len(result.get("recommendations", [])),
        )

        # Validate and normalize recommendations
        recs = []
        for r in result.get("recommendations", []):
            recs.append(
                Recommendation(
                    name=r.get("name", ""),
                    url=r.get("url", ""),
                    test_type=r.get("test_type", ""),
                )
            )

        return ChatResponse(
            reply=result.get("reply", ""),
            recommendations=recs,
            end_of_conversation=result.get("end_of_conversation", False),
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        # Config errors (missing API key etc.)
        logger.error("Runtime error: %s", e)
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /chat")
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
