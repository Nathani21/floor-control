"""Floor control for multi-agent LLM conversations."""

from .addressee import detect_addressee
from .agents import MockAgent, demo_agents
from .controller import FloorController
from .models import HUMAN, Message, TurnRecord
from .strategies import STRATEGY_NAMES, make_strategy

__all__ = [
    "HUMAN",
    "STRATEGY_NAMES",
    "FloorController",
    "Message",
    "MockAgent",
    "TurnRecord",
    "demo_agents",
    "detect_addressee",
    "make_strategy",
]
