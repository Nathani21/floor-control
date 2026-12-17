"""Floor control without a referee: every agent decides for itself, in simulated time.

Part 1 (controller.py) has a central referee that sees every bid at once and picks
a speaker instantly. That is the "waiter" solution to dining philosophers, and it
makes collisions impossible. Here the referee is gone. Each agent:

  1. notices the new message after its own reaction time,
  2. may wait (backoff), depending on the protocol,
  3. may listen first: is someone already typing, or has someone answered?
  4. starts writing its reply, which takes seconds (model latency),
  5. may yield (stop writing) if it then sees that someone else started first.

Others only see "X is typing" after a sense delay, the time for the typing signal
to reach them. Two agents that start within that delay of each other cannot know
about each other: that window is where collisions come from, exactly as on Ethernet.

Time is simulated, not waited for, so runs are instant and repeatable. Randomness
is passed in as a random() function. Pure logic: no I/O.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .addressee import detect_addressee
from .agents import Agent
from .models import HUMAN, Message, TurnRecord

PROTOCOLS = (
    "free-for-all",  # no listening: everyone interested just answers (the problem)
    "listen-first",  # listen once before starting; stay quiet if someone is typing
    "listen-and-yield",  # listen first, and stop writing if an earlier starter shows up
    "random-backoff",  # wait a random time, then listen-and-yield (CSMA/CA-style)
    "bid-backoff",  # wait less the more you want to speak, then listen-and-yield
    "central-waiter",  # Part 1's referee, with the time it takes to ask it
)
_LISTENS = {"listen-first", "listen-and-yield", "random-backoff", "bid-backoff"}
_YIELDS = {"listen-and-yield", "random-backoff", "bid-backoff"}


@dataclass(frozen=True)
class Timing:
    """How long things take, in seconds. Ranges are (low, high) for a uniform draw.

    reaction: from the message arriving to an agent deciding whether to answer.
    generation: from starting a reply to posting it (model latency).
    sense_delay: from an agent starting to type to others seeing it.
    backoff_window: the longest wait for the backoff protocols (jitter included).
    threshold: the bid an agent needs before it wants to speak at all.
    """

    reaction: tuple[float, float] = (0.2, 0.8)
    generation: tuple[float, float] = (1.5, 4.0)
    sense_delay: float = 0.3
    backoff_window: float = 2.0
    threshold: float = 0.5

    def __post_init__(self) -> None:
        numbers = (*self.reaction, *self.generation, self.sense_delay, self.backoff_window, self.threshold)
        if not all(math.isfinite(n) for n in numbers):
            raise ValueError("timing values must be finite numbers (not nan or inf)")
        for label, (low, high) in (("reaction", self.reaction), ("generation", self.generation)):
            if not 0 <= low <= high:
                raise ValueError(f"{label} must be (low, high) with 0 <= low <= high")
        if self.sense_delay < 0 or self.backoff_window < 0:
            raise ValueError("sense_delay and backoff_window can't be negative")


@dataclass
class Attempt:
    """One agent's try for the floor: it started writing at start and would post at end."""

    agent: str
    start: float
    end: float
    yielded_at: float | None = None  # set if it stopped writing before posting

    @property
    def posted(self) -> bool:
        """True when the reply was finished and posted."""
        return self.yielded_at is None

    @property
    def wasted_seconds(self) -> float:
        """Writing time thrown away by yielding (0 for a posted reply)."""
        return 0.0 if self.posted else self.yielded_at - self.start


@dataclass
class TimedTurn:
    """Everything that happened after one human message, with times."""

    message: Message
    addressee: str | None
    bids: dict[str, float]
    protocol: str
    attempts: list[Attempt] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)  # reply texts in speaker order, once generated

    @property
    def speakers(self) -> list[str]:
        """Agents whose replies were posted, in the order they appeared."""
        return [a.agent for a in sorted((a for a in self.attempts if a.posted), key=lambda a: a.end)]

    @property
    def collision(self) -> bool:
        """True when more than one reply was posted."""
        return len(self.speakers) > 1

    @property
    def first_reply_at(self) -> float | None:
        """Seconds from the human message to the first posted reply (None if silence)."""
        ends = [a.end for a in self.attempts if a.posted]
        return min(ends) if ends else None

    @property
    def wasted_attempts(self) -> int:
        """Replies started and then abandoned."""
        return sum(1 for a in self.attempts if not a.posted)

    @property
    def wasted_seconds(self) -> float:
        """Total writing time thrown away (for a real model: tokens paid for and discarded)."""
        return sum(a.wasted_seconds for a in self.attempts)

    def to_record(self, replies: Sequence[str] | None = None) -> TurnRecord:
        """The same turn as a Part 1 TurnRecord, so metrics and scoring can be reused.

        Uses the stored replies unless others are given (for a lone simulate_turn).
        """
        texts = self.replies if replies is None else replies
        return TurnRecord(self.message, self.addressee, dict(self.bids), self.speakers, self.protocol, list(texts))


def _uniform(random: Callable[[], float], span: tuple[float, float]) -> float:
    low, high = span
    return low + (high - low) * random()


def _busy(attempts: Sequence[Attempt], t: float, d: float) -> bool:
    """Would an agent listening at time t notice someone typing, or a posted reply?

    A start becomes visible d seconds later. A posted reply stays visible (the
    question has been answered); a yielded attempt stops being visible d seconds
    after it stopped.
    """
    for a in attempts:
        if a.start + d <= t and (a.posted or t < a.yielded_at + d):
            return True
    return False


def simulate_turn(message: Message, agents: Sequence[Agent], history: list[Message], protocol: str,
                  timing: Timing, random: Callable[[], float]) -> TimedTurn:
    """Simulate one human message under a protocol and return what happened.

    Every agent reads the message itself. If it names an agent, only that agent
    tries to answer (a local rule each agent follows, not a referee's decision).
    Otherwise each agent whose bid reaches timing.threshold tries.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol!r}. Choose one of: {', '.join(PROTOCOLS)}")
    names = [a.name for a in agents]
    bids = {a.name: max(0.0, min(1.0, a.bid(message, history))) for a in agents}
    addressee = detect_addressee(message.text, names)
    turn = TimedTurn(message, addressee, bids, protocol)
    contenders = [addressee] if addressee else [n for n in names if bids[n] >= timing.threshold]
    if not contenders:
        return turn
    d = timing.sense_delay

    if protocol == "central-waiter":
        # Every agent sends its bid to the referee once it has read the message (it can't
        # know who will stay quiet), the referee picks, and the answer travels back.
        heard_from_all = max(_uniform(random, timing.reaction) for _ in names)
        winner = addressee or max(contenders, key=lambda n: (bids[n], -names.index(n)))
        start = heard_from_all + 2 * d
        turn.attempts.append(Attempt(winner, start, start + _uniform(random, timing.generation)))
        return turn

    decide_at = {}
    for name in contenders:
        wait = 0.0
        if not addressee and protocol == "random-backoff":
            wait = timing.backoff_window * random()
        elif not addressee and protocol == "bid-backoff":
            # Higher bids wait less. 90% of the window follows the bid and the last 10%
            # is jitter that splits exact ties, so the wait never exceeds the window.
            wait = timing.backoff_window * (0.9 * (1 - bids[name]) + 0.1 * random())
        decide_at[name] = _uniform(random, timing.reaction) + wait

    for name in sorted(contenders, key=lambda n: (decide_at[n], names.index(n))):
        t = decide_at[name]
        if protocol in _LISTENS and _busy(turn.attempts, t, d):
            continue  # someone is typing or has answered: stay quiet
        attempt = Attempt(name, t, t + _uniform(random, timing.generation))
        if protocol in _YIELDS:
            for other in turn.attempts:
                # An earlier starter is visible from other.start + d until d after it
                # stopped (forever once posted). The newcomer yields if that window opens
                # while it is still writing. An exact tie: neither started first, so both
                # yield, because they see each other at the same moment.
                seen_from = other.start + d
                seen_until = float("inf") if other.posted else other.yielded_at + d
                if attempt.yielded_at is None and seen_from < attempt.end and seen_until > attempt.start:
                    attempt.yielded_at = max(seen_from, attempt.start)
                if other.start == attempt.start and other.posted and seen_from < other.end:
                    other.yielded_at = seen_from
        turn.attempts.append(attempt)
    return turn


def simulate_conversation(texts: Sequence[str], agents: Sequence[Agent], protocol: str, timing: Timing,
                          random: Callable[[], float]) -> list[TimedTurn]:
    """Simulate human messages one after another. Posted replies join the shared history.

    Agents answering the same message write at the same time, so each one sees the
    history as it was when the message arrived, not its rivals' replies. Reply texts
    are stored on each turn in speaker order.
    """
    by_name = {a.name: a for a in agents}
    history: list[Message] = []
    turns = []
    for text in texts:
        message = Message(HUMAN, text)
        history.append(message)
        snapshot = list(history)
        turn = simulate_turn(message, agents, snapshot, protocol, timing, random)
        turn.replies = [by_name[name].reply(message, snapshot) for name in turn.speakers]
        history.extend(Message(name, text) for name, text in zip(turn.speakers, turn.replies))
        turns.append(turn)
    return turns


def timing_scores(turns: Sequence[TimedTurn]) -> dict[str, float | int]:
    """Time and waste for a conversation: mean and worst wait for a first reply, wasted work.

    Silent turns have no wait, so the mean covers only answered_turns; keep that count
    to combine means from several conversations correctly.
    """
    waits = [t.first_reply_at for t in turns if t.first_reply_at is not None]
    return {
        "answered_turns": len(waits),
        "mean_first_reply_s": sum(waits) / len(waits) if waits else 0.0,
        "max_first_reply_s": max(waits) if waits else 0.0,
        "wasted_attempts": sum(t.wasted_attempts for t in turns),
        "wasted_seconds": sum(t.wasted_seconds for t in turns),
    }
