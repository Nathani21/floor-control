"""One visitor's chat session, and the JSON events the chat page sends and receives.

No FastAPI imports here, so this module is tested without a server.
Each WebSocket connection gets its own ChatSession: visitors never share a chat.
"""

import random
from typing import Any

from floorcontrol import STRATEGY_NAMES, FloorController, demo_agents, make_strategy
from floorcontrol.metrics import summarize

DEFAULT_STRATEGY = "bidding"
MAX_MESSAGE_CHARS = 500
MAX_TURNS = 200  # keeps one session's memory bounded on a shared server


class SessionError(ValueError):
    """A problem with what the visitor sent. Its message is safe to show them."""


class ChatSession:
    """A chat between one person and the demo agents, under one strategy.

    seed makes random-backoff repeatable in tests; leave it None in the app.
    """

    def __init__(self, strategy: str = DEFAULT_STRATEGY, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self.reset(strategy)

    def reset(self, strategy: str) -> None:
        """Start a fresh conversation under a strategy (history and metrics are cleared)."""
        if strategy not in STRATEGY_NAMES:
            raise SessionError(f"Unknown strategy {strategy!r}")
        self.strategy = strategy
        self.agents = demo_agents()
        self.controller = FloorController(self.agents, make_strategy(strategy, random=self._rng.random))

    def info(self) -> dict[str, Any]:
        """The session event: current strategy, all strategies and the agents."""
        return {
            "type": "session",
            "strategy": self.strategy,
            "strategies": list(STRATEGY_NAMES),
            "agents": [
                {"name": a.name, "persona": a.persona, "expertise": list(a.expertise)}
                for a in self.agents
            ],
        }

    def say(self, text: object) -> dict[str, Any]:
        """Post one message and return the turn event: who spoke, the bids and the metrics."""
        if not isinstance(text, str) or not text.strip():
            raise SessionError("Type a message first")
        if len(text) > MAX_MESSAGE_CHARS:
            raise SessionError(f"Messages are limited to {MAX_MESSAGE_CHARS} characters")
        if len(self.controller.records) >= MAX_TURNS:
            raise SessionError(f"This chat reached {MAX_TURNS} turns. Switch strategy to start a new one")

        replies = self.controller.post(text)
        record = self.controller.records[-1]
        return {
            "type": "turn",
            "message": record.message.text,
            "addressee": record.addressee,
            "bids": record.bids,
            "speakers": record.speakers,
            "collision": record.collision,
            "replies": [{"sender": r.sender, "text": r.text} for r in replies],
            "metrics": summarize(self.controller.records, self.controller.agent_names),
        }


def handle_event(session: ChatSession, event: object) -> dict[str, Any]:
    """Apply one event from the chat page and return the event to send back.

    Accepted events:
      {"type": "say", "text": "..."}         -> a turn event
      {"type": "strategy", "name": "..."}    -> a session event (the chat restarts)
    Anything invalid returns {"type": "error", "message": "..."} instead of raising.
    """
    try:
        if not isinstance(event, dict):
            raise SessionError("Events must be JSON objects")
        match event.get("type"):
            case "say":
                return session.say(event.get("text"))
            case "strategy":
                name = event.get("name")
                if not isinstance(name, str):
                    raise SessionError("Pick a strategy")
                session.reset(name)
                return session.info()
            case other:
                raise SessionError(f"Unknown event type {other!r}")
    except SessionError as error:
        return {"type": "error", "message": str(error)}
