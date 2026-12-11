"""Agents that can bid for the floor and reply.

MockAgent is deterministic and needs no API key, so tests and demos run offline.
A real LLM agent (a later PR) only has to provide the same two methods.
"""

import unicodedata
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


def _is_word_char(char: str) -> bool:
    """Letters (L), digits (N), combining marks (M) and apostrophes belong to words.

    Marks matter: Hindi vowel signs such as the one in "नमस्ते" are marks, and
    dropping them would make different words look identical. Underscores are
    connector punctuation (Pc), so "python_script" splits into two words.
    """
    return char == "'" or unicodedata.category(char)[0] in "LNM"


def tokenize(text: str) -> set[str]:
    """Lowercase words in a text, without punctuation, in any script.

    Text is NFC-normalised first, so "café" typed as one character or as
    "e" plus a combining accent gives the same word. Apostrophes count only
    inside a word: "don't" stays whole, "'python'" becomes "python", and a
    lone "'" is not a word. Phone keyboards' curly apostrophe (’) counts as '.
    """
    words: set[str] = set()
    current: list[str] = []

    def flush() -> None:
        word = "".join(current).strip("'")
        if word:
            words.add(word)
        current.clear()

    text = unicodedata.normalize("NFC", text).lower().replace("\u2019", "'")
    for char in text:
        if _is_word_char(char):
            current.append(char)
        else:
            flush()
    flush()
    return words


def _keyword_matches(keyword: str, words: set[str]) -> bool:
    """True when every word of the keyword, tokenized the same way as messages, is in words.

    Tokenizing the keyword too means "python_script" becomes {"python", "script"},
    the same split a message gets, so custom underscore keywords still match.
    A keyword with no words (empty or only punctuation) never matches.
    """
    keyword_words = tokenize(keyword)
    return bool(keyword_words) and keyword_words <= words


@dataclass
class MockAgent:
    """A rule-based stand-in for an LLM agent.

    It bids higher when the message mentions its expertise keywords:
    0.1 with no match, plus 0.3 per matching keyword, capped at 1.0.
    A keyword of several words ("python_script", "blood pressure") matches when
    all its words appear in the message, in any order.
    It never bids on its own messages.
    """

    name: str
    persona: str
    expertise: tuple[str, ...] = ()

    def bid(self, message: Message, history: list[Message]) -> float:
        if message.sender == self.name:
            return 0.0
        words = tokenize(message.text)
        hits = sum(1 for keyword in self.expertise if _keyword_matches(keyword, words))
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
