"""Agents that can bid for the floor and reply.

MockAgent is deterministic and needs no API key, so tests and demos run offline.
A real LLM agent (a later PR) only has to provide the same two methods.
"""

import re
from dataclasses import dataclass
from typing import Protocol

from .models import Message


class Agent(Protocol):
    """Anything the controller can give the floor to."""

    name: str

    def bid(self, message: Message, history: list[Message]) -> float:
        """How much this agent wants to answer, from 0.0 (not at all) to 1.0."""
        ...

    def reply(self, message: Message, history: list[Message]) -> str:
        """The agent's full reply. Only called for agents granted the floor."""
        ...


def tokenize(text: str) -> set[str]:
    """Lowercase words in a text, without punctuation.

    Unicode-aware: \\w matches letters in any script, so "café" and "東京" stay whole words.
    """
    return set(re.findall(r"[\w']+", text.lower()))


@dataclass
class MockAgent:
    """A rule-based stand-in for an LLM agent.

    It bids higher when the message mentions its expertise keywords:
    0.1 with no match, plus 0.3 per matching keyword, capped at 1.0.
    It never bids on its own messages.
    """

    name: str
    persona: str
    expertise: tuple[str, ...] = ()

    def bid(self, message: Message, history: list[Message]) -> float:
        if message.sender == self.name:
            return 0.0
        words = tokenize(message.text)
        hits = sum(1 for keyword in self.expertise if keyword.lower() in words)
        return min(1.0, 0.1 + 0.3 * hits)

    def reply(self, message: Message, history: list[Message]) -> str:
        return f"({self.persona}) On \"{message.text[:60]}\": here is my take."


def demo_agents() -> list[MockAgent]:
    """Three agents with distinct expertise, used by the demo and the tests."""
    return [
        MockAgent("Ada", "software engineer", ("code", "bug", "python", "deploy", "api")),
        MockAgent("Bayo", "doctor", ("health", "sleep", "pain", "diet", "doctor")),
        MockAgent("Chi", "economist", ("money", "price", "inflation", "naira", "budget")),
    ]
