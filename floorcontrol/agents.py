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
        MockAgent("Marcus", "software engineer", ("code", "bug", "python", "deploy", "api")),
        MockAgent("Julia", "doctor", ("health", "sleep", "pain", "diet", "doctor")),
        MockAgent("Felix", "economist", ("money", "price", "inflation", "naira", "budget")),
    ]


QUESTION_WORDS = frozenset(
    {"what", "how", "why", "when", "where", "who", "which", "should", "can", "could", "is", "are",
     "do", "does", "any", "advice", "tips", "help", "give", "tell", "recommend", "suggest"}
)


def looks_like_question(text: str) -> bool:
    """A question mark, or a first word that usually starts a question or a request for help."""
    if "?" in text:
        return True
    words = text.strip().lower().split()
    return bool(words) and words[0].strip(",.:;!") in QUESTION_WORDS


@dataclass
class GeneralistAgent:
    """An agent that could answer almost anything, so several agents want the floor at once.

    Stands in for an LLM's own judgement of "should I answer this?":
    0.6 for anything that looks like a question, plus 0.1 per interest keyword
    (capped at 1.0), and 0.1 for small talk. Interests give a mild preference,
    not a specialty, so bids are often equal and agents genuinely compete.
    """

    name: str
    persona: str
    expertise: tuple[str, ...] = ()

    def bid(self, message: Message, history: list[Message]) -> float:
        """How much this agent wants to answer, 0.0 to 1.0.

        0.0 for its own message, 0.1 for anything that isn't question-like,
        otherwise 0.6 plus 0.1 per matching interest keyword, capped at 1.0.
        history is accepted to match the Agent protocol and not used.
        """
        if message.sender == self.name:
            return 0.0
        if not looks_like_question(message.text):
            return 0.1
        words = tokenize(message.text)
        hits = sum(1 for keyword in self.expertise if _keyword_matches(keyword, words))
        return min(1.0, 0.6 + 0.1 * hits)

    def reply(self, message: Message, history: list[Message]) -> str:
        """A fixed, offline reply: the persona in brackets and the first 60 characters of the message."""
        return f"({self.persona}) On \"{message.text[:60]}\": here is my take."


def generalist_agents() -> list[GeneralistAgent]:
    """Three all-rounders with overlapping interests: the hard case for floor control."""
    return [
        GeneralistAgent("Marcus", "all-round assistant who likes tech", ("code", "python", "app", "learn")),
        GeneralistAgent("Julia", "all-round assistant who likes wellbeing", ("sleep", "health", "exams", "learn")),
        GeneralistAgent("Felix", "all-round assistant who likes planning", ("budget", "money", "plan", "project")),
    ]
