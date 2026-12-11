"""One visitor's chat session, and the JSON events the chat page sends and receives.

No FastAPI imports here, so this module is tested without a server.
Each WebSocket connection gets its own ChatSession: visitors never share a chat.
"""

import random
from typing import Any

from floorcontrol import STRATEGY_NAMES, FloorController, demo_agents, make_strategy
from floorcontrol.metrics import summarize

from .llm import Completer
from .llm_agents import BID_MODES, LLMAgent

DEFAULT_STRATEGY = "bidding"
MAX_MESSAGE_CHARS = 500
MAX_TURNS = 200  # keeps one session's memory bounded on a shared server
AGENT_MODES = ("mock", "llm")


class SessionError(ValueError):
    """A problem with what the visitor sent. Its message is safe to show them."""


class ChatSession:
    """A chat between one person and the demo agents, under one strategy.

    agent_mode "mock" uses the keyword MockAgents (free, offline).
    agent_mode "llm" uses LLMAgents and needs llm_client (None means no API key was set).
    bid_mode is "keywords" or "llm" and only matters in llm mode.
    seed makes random-backoff repeatable in tests; leave it None in the app.
    """

    def __init__(
        self,
        strategy: str = DEFAULT_STRATEGY,
        seed: int | None = None,
        llm_client: Completer | None = None,
        bid_mode: str = "keywords",
    ) -> None:
        if bid_mode not in BID_MODES:
            raise ValueError(f"bid_mode must be one of {BID_MODES}, not {bid_mode!r}")
        self._rng = random.Random(seed)
        self.llm_client = llm_client
        self.bid_mode = bid_mode
        self.agent_mode = "mock"
        self.reset(strategy)

    @property
    def llm_available(self) -> bool:
        """True when an API key was configured, so llm mode can be switched on."""
        return self.llm_client is not None

    def _build_agents(self) -> list:
        mocks = demo_agents()
        if self.agent_mode == "mock" or self.llm_client is None:
            return mocks
        room = tuple(m.name for m in mocks)
        return [
            LLMAgent(m.name, m.persona, m.expertise, self.llm_client, room=room, bid_mode=self.bid_mode)
            for m in mocks
        ]

    def reset(self, strategy: str) -> None:
        """Start a fresh conversation under a strategy (history and metrics are cleared)."""
        if strategy not in STRATEGY_NAMES:
            raise SessionError(f"Unknown strategy {strategy!r}")
        self.strategy = strategy
        self.agents = self._build_agents()
        self.controller = FloorController(self.agents, make_strategy(strategy, random=self._rng.random))

    def set_agent_mode(self, mode: str) -> None:
        """Switch between mock and LLM agents. The chat restarts under the same strategy."""
        if mode not in AGENT_MODES:
            raise SessionError(f"Unknown agent mode {mode!r}")
        if mode == "llm" and not self.llm_available:
            raise SessionError("LLM agents need OPENROUTER_API_KEY set on the server")
        self.agent_mode = mode
        self.reset(self.strategy)

    @property
    def llm_requests(self) -> int:
        """Model requests made so far by this session's client (0 without one)."""
        return self.llm_client.requests_made if self.llm_client is not None else 0

    def info(self) -> dict[str, Any]:
        """The session event: strategy, agent mode and the agents."""
        return {
            "type": "session",
            "strategy": self.strategy,
            "strategies": list(STRATEGY_NAMES),
            "agent_mode": self.agent_mode,
            "agent_modes": list(AGENT_MODES),
            "llm_available": self.llm_available,
            "llm_model": getattr(self.llm_client, "model", None),
            "bid_mode": self.bid_mode,
            "llm_requests_total": self.llm_requests,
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

        requests_before = self.llm_requests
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
            "llm_requests_this_turn": self.llm_requests - requests_before,
            "llm_requests_total": self.llm_requests,
            "metrics": summarize(self.controller.records, self.controller.agent_names),
        }


def handle_event(session: ChatSession, event: object) -> dict[str, Any]:
    """Apply one event from the chat page and return the event to send back.

    Accepted events:
      {"type": "say", "text": "..."}         -> a turn event
      {"type": "strategy", "name": "..."}    -> a session event (the chat restarts)
      {"type": "agents", "mode": "llm"}      -> a session event (the chat restarts)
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
            case "agents":
                mode = event.get("mode")
                if not isinstance(mode, str):
                    raise SessionError("Pick an agent mode")
                session.set_agent_mode(mode)
                return session.info()
            case other:
                raise SessionError(f"Unknown event type {other!r}")
    except SessionError as error:
        return {"type": "error", "message": str(error)}
