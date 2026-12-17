"""Floor-control strategies: given a new message, who may speak?

Every strategy returns a list of agent names:
  - []          nobody speaks (silence is a valid answer)
  - ["Marcus"]     one agent speaks (the goal)
  - ["Marcus", …]  several speak at once (a collision)
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .models import Message


@dataclass
class Turn:
    """Everything a strategy may look at for one incoming message.

    get_bids is lazy: strategies that never call it cost no bid requests,
    which matters once bids come from a paid LLM API.
    """

    message: Message
    agent_names: tuple[str, ...]
    addressee: str | None
    recent_speakers: list[str]
    get_bids: Callable[[], dict[str, float]]


class Strategy(Protocol):
    name: str

    def choose(self, turn: Turn) -> list[str]:
        """Return the agents allowed to speak, in speaking order."""
        ...


def _best(scores: dict[str, float], order: tuple[str, ...]) -> tuple[str, float]:
    """Highest score; ties go to the agent listed first, so results are repeatable."""
    best = max(order, key=lambda name: (scores[name], -order.index(name)))
    return best, scores[best]


@dataclass
class NoControl:
    """Baseline: every agent answers every message (the problem we are fixing)."""

    name: str = "no-control"

    def choose(self, turn: Turn) -> list[str]:
        return list(turn.agent_names)


@dataclass
class RoundRobin:
    """A talking-stick token passed in a fixed order. Fair, but ignores relevance."""

    name: str = "round-robin"
    _next: int = field(default=0, repr=False)

    def choose(self, turn: Turn) -> list[str]:
        if not turn.agent_names:
            return []
        speaker = turn.agent_names[self._next % len(turn.agent_names)]
        self._next += 1
        return [speaker]


@dataclass
class AddresseeFirst:
    """The addressed agent answers; open questions fall back to round-robin."""

    name: str = "addressee-first"
    fallback: RoundRobin = field(default_factory=RoundRobin)

    def choose(self, turn: Turn) -> list[str]:
        if turn.addressee:
            return [turn.addressee]
        return self.fallback.choose(turn)


@dataclass
class Bidding:
    """The addressed agent answers; otherwise the highest bid wins.

    If even the highest bid is below threshold, nobody speaks.
    """

    threshold: float = 0.5
    name: str = "bidding"

    def choose(self, turn: Turn) -> list[str]:
        if turn.addressee:
            return [turn.addressee]
        if not turn.agent_names:
            return []
        best, score = _best(turn.get_bids(), turn.agent_names)
        return [best] if score >= self.threshold else []


@dataclass
class FairBidding:
    """Bidding with a penalty for agents that spoke recently, to prevent starvation.

    adjusted bid = bid - penalty * (times the agent spoke in the last `window` turns)
    """

    threshold: float = 0.5
    penalty: float = 0.2
    window: int = 3
    name: str = "fair-bidding"

    def choose(self, turn: Turn) -> list[str]:
        if turn.addressee:
            return [turn.addressee]
        if not turn.agent_names:
            return []
        recent = turn.recent_speakers[-self.window :] if self.window > 0 else []
        bids = turn.get_bids()
        adjusted = {name: bids[name] - self.penalty * recent.count(name) for name in turn.agent_names}
        best, score = _best(adjusted, turn.agent_names)
        return [best] if score >= self.threshold else []


@dataclass
class RandomBackoff:
    """Decentralised, like Ethernet's CSMA: no referee picks a winner.

    Each agent that wants to speak (bid >= threshold) waits a random delay.
    The first to finish waiting speaks; anyone who starts within
    collision_window_ms of it has already begun too, so both speak (a collision).
    An addressed agent answers at once with no delay.

    `random` is passed in so tests can make the delays exact.
    """

    random: Callable[[], float]
    threshold: float = 0.5
    max_delay_ms: float = 1000.0
    collision_window_ms: float = 50.0
    name: str = "random-backoff"

    def choose(self, turn: Turn) -> list[str]:
        if turn.addressee:
            return [turn.addressee]
        bids = turn.get_bids()
        delays = {
            name: self.random() * self.max_delay_ms
            for name in turn.agent_names
            if bids[name] >= self.threshold
        }
        if not delays:
            return []
        first = min(delays.values())
        speakers = [n for n, d in delays.items() if d - first <= self.collision_window_ms]
        return sorted(speakers, key=lambda n: delays[n])


STRATEGY_NAMES = (
    "no-control",
    "round-robin",
    "addressee-first",
    "bidding",
    "fair-bidding",
    "random-backoff",
)


def make_strategy(name: str, random: Callable[[], float] | None = None) -> Strategy:
    """Build a strategy by name. random-backoff needs a random() function."""
    match name:
        case "no-control":
            return NoControl()
        case "round-robin":
            return RoundRobin()
        case "addressee-first":
            return AddresseeFirst()
        case "bidding":
            return Bidding()
        case "fair-bidding":
            return FairBidding()
        case "random-backoff":
            if random is None:
                raise ValueError("random-backoff needs a random() function")
            return RandomBackoff(random=random)
    raise ValueError(f"Unknown strategy {name!r}. Choose one of: {', '.join(STRATEGY_NAMES)}")
