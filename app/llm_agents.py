"""Agents backed by a real language model, with the same bid() and reply() as MockAgent.

Bids can come from keywords (free, instant) or from the model (one extra request
per agent per turn). On the free tier that difference matters, so keywords are the default.
"""

import re
from dataclasses import dataclass

from floorcontrol import Message, MockAgent

from .llm import Completer, LLMError

HISTORY_LIMIT = 12  # recent messages sent with each request
BID_MODES = ("keywords", "llm")


def _format_history(history: list[Message], limit: int = HISTORY_LIMIT) -> str:
    """Recent messages as plain lines, "name: text", oldest first."""
    return "\n".join(f"{m.sender}: {m.text}" for m in history[-limit:])


def parse_bid(text: str, fallback: float | None) -> float | None:
    """Read a 0–1 score from a model's answer.

    Takes the first number in the text, including ones written without a
    leading zero (".8"). A value above 1 and up to 100 is read as a
    percentage. No number at all returns fallback.
    """
    match = re.search(r"\d*\.\d+|\d+", text)
    if not match:
        return fallback
    value = float(match.group())
    if 1 < value <= 100:
        value /= 100
    return max(0.0, min(1.0, value))


@dataclass
class LLMAgent:
    """An agent whose replies, and optionally bids, come from a language model.

    room lists every agent's name so the prompt can say who else is in the chat.
    A failed model call never crashes the chat: bids fall back to keywords and
    replies become a short note saying what went wrong.
    """

    name: str
    persona: str
    expertise: tuple[str, ...]
    client: Completer
    room: tuple[str, ...] = ()
    bid_mode: str = "keywords"

    def __post_init__(self) -> None:
        if self.bid_mode not in BID_MODES:
            raise ValueError(f"bid_mode must be one of {BID_MODES}, not {self.bid_mode!r}")
        self._keywords = MockAgent(self.name, self.persona, self.expertise)
        self.reply_failures = 0  # replies that became a "[... could not reply]" note
        self.bid_fallbacks = 0  # model bids that fell back to keywords (bid_mode "llm" only)

    def bid(self, message: Message, history: list[Message]) -> float:
        """Keyword bid, or the model's 0–1 score when bid_mode is "llm"."""
        if message.sender == self.name:
            return 0.0
        keyword_bid = self._keywords.bid(message, history)
        if self.bid_mode == "keywords":
            return keyword_bid
        prompt = [
            {
                "role": "system",
                "content": (
                    f"You decide whether {self.name}, a {self.persona} "
                    f"(expertise: {', '.join(self.expertise) or 'general'}), should answer the latest "
                    "message in a group chat. Reply with only a number from 0 to 1: "
                    f"1 means it is clearly for {self.name}, 0 means it is not relevant to {self.name}."
                ),
            },
            {"role": "user", "content": f"Chat so far:\n{_format_history(history)}\n\nScore for {self.name}:"},
        ]
        try:
            answer = self.client.complete(prompt, max_tokens=200, temperature=0.0)
        except LLMError:
            self.bid_fallbacks += 1
            return keyword_bid
        score = parse_bid(answer, None)
        if score is None:
            self.bid_fallbacks += 1
            return keyword_bid
        return score

    def reply(self, message: Message, history: list[Message]) -> str:
        """The model's reply in character, or a short note if the call failed."""
        others = [n for n in self.room if n != self.name]
        prompt = [
            {
                "role": "system",
                "content": (
                    f"You are {self.name}, a {self.persona}, in a group chat with one human"
                    + (f" and other AI agents ({', '.join(others)})" if others else "")
                    + f". Reply only as {self.name}, in at most three short sentences. "
                    "Don't repeat what others already said, and don't write lines for anyone else."
                ),
            },
            {"role": "user", "content": f"Chat so far:\n{_format_history(history)}\n\nYour reply as {self.name}:"},
        ]
        try:
            text = self.client.complete(prompt, max_tokens=800, temperature=0.7)
        except LLMError as error:
            self.reply_failures += 1
            return f"[{self.name} could not reply: {error}]"
        # Models sometimes start with their own name ("Marcus: ..."); the chat already shows it.
        return re.sub(rf"^\s*{re.escape(self.name)}\s*:\s*", "", text)
