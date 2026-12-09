"""FastAPI server: serves the chat page and one WebSocket chat per visitor.

Run locally:  uvicorn app.main:app --reload
"""

from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from floorcontrol import STRATEGY_NAMES

from .session import ChatSession, handle_event

STATIC_DIR = Path(__file__).parent / "static"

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
    session = ChatSession()
    await websocket.send_json(session.info())
    try:
        while True:
            try:
                event = await websocket.receive_json()
            except ValueError:  # not valid JSON
                await websocket.send_json({"type": "error", "message": "Events must be valid JSON"})
                continue
            await websocket.send_json(handle_event(session, event))
    except WebSocketDisconnect:
        return
