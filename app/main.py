"""FastAPI server: serves the chat page and one WebSocket chat per visitor.

Run locally:  uvicorn app.main:app --reload
With LLM agents, put OPENROUTER_API_KEY in .env and run:
              uvicorn app.main:app --reload --env-file .env
"""

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from floorcontrol import STRATEGY_NAMES

from .llm import client_from_env
from .llm_agents import BID_MODES
from .session import ChatSession, handle_event

STATIC_DIR = Path(__file__).parent / "static"


def _bid_mode_from_env() -> str:
    """FLOOR_BID_MODE: "keywords" (default, free) or "llm" (one extra model request per agent per turn)."""
    mode = os.environ.get("FLOOR_BID_MODE", "").strip().lower() or "keywords"
    return mode if mode in BID_MODES else "keywords"


def new_session() -> ChatSession:
    """A fresh session with its own OpenRouter client, so request counts are per visitor."""
    return ChatSession(llm_client=client_from_env(), bid_mode=_bid_mode_from_env())


app = FastAPI(title="floor-control", description="Who speaks next in a multi-agent chat?")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The chat page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    """For the host's health check."""
    return {"status": "ok"}


@app.get("/api/strategies")
def strategies() -> dict[str, list[str]]:
    """The strategy names the chat page can switch between."""
    return {"strategies": list(STRATEGY_NAMES)}


@app.websocket("/ws")
async def chat(websocket: WebSocket) -> None:
    """One visitor's chat. The session lives only as long as the connection."""
    await websocket.accept()
    session = new_session()
    await websocket.send_json(session.info())
    try:
        while True:
            try:
                event = await websocket.receive_json()
            except ValueError:  # not valid JSON
                await websocket.send_json({"type": "error", "message": "Events must be valid JSON"})
                continue
            # Model calls can take seconds; a thread keeps other visitors' chats responsive.
            reply = await asyncio.to_thread(handle_event, session, event)
            await websocket.send_json(reply)
    except WebSocketDisconnect:
        return
