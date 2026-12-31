"""Agents replying to each other: where livelock and starvation come from.

decentral.py asks who answers one human message. Here that message opens a
discussion: every posted reply is something the other agents may respond to, so
they compete for the floor again and again. Two classic concurrency failures
become possible.

  Livelock: everyone stays busy and nothing gets done. Two agents start typing
  together, both politely stop, both wait the same time, and start together again.
  (Philosophers who all put their fork down and pick it up again in step.)

  Starvation: the discussion moves along, but one agent that wants to speak keeps
  being passed over. (A philosopher whose neighbours always eat first.)

Four rules, a cause and a cure for each:

  fixed-retry   after a collision, wait a fixed time and retry      -> can livelock
  random-retry  wait a random time from a range that doubles with
                each collision (Ethernet's exponential backoff)     -> cures livelock
  bid-first     the more you want to speak, the sooner you try      -> can starve
  bid-aging     the same, but wanting grows each time you're
                passed over                                         -> eases starvation

Every rule listens before starting. If two agents still overlap, both stop when
they see each other, as on Ethernet. (decentral.py's protocols let the earlier
starter carry on, which avoids livelock but needs agents to agree on who was first.)

Time is simulated and randomness is passed in. Pure logic: no I/O.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .agents import Agent
from .decentral import Timing
from .metrics import gini
from .models import HUMAN, Message

RULES = ("fixed-retry", "random-retry", "bid-first", "bid-aging")
_BY_BID = {"bid-first", "bid-aging"}
_MAX_DOUBLINGS = 5  # the random retry range stops growing after this many collisions
_EPSILON = 1e-9  # so rounding can't turn "exactly one sense delay apart" into an overlap


@dataclass(frozen=True)
class DiscussionSettings:
    """How a discussion runs.

    retry_wait: seconds to wait after a collision (random rules: the first range).
    aging: how much an agent's bid grows each time it is passed over (bid-aging only).
    max_replies: end the discussion after this many replies.
    stall_after: seconds without anyone holding the floor before it counts as livelock.
    """

    retry_wait: float = 1.0
    aging: float = 0.1
    max_replies: int = 12
    stall_after: float = 30.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(n) for n in (self.retry_wait, self.aging, self.stall_after)):
            raise ValueError("discussion settings must be finite numbers (not nan or inf)")
        if self.retry_wait < 0 or self.aging < 0:
            raise ValueError("retry_wait and aging can't be negative")
        if self.stall_after <= 0:
            raise ValueError("stall_after must be more than 0")
        if self.max_replies < 1:
            raise ValueError("max_replies must be at least 1")


@dataclass(frozen=True)
class Round:
    """One competition for the floor, from a message arriving to the next reply.

    wanted: agents that wanted to speak. speaker: who got to (None if it stalled).
    opened_at / closed_at: when the message arrived, and when the reply was posted
    (or when the round was given up as stalled).
    collisions: times two or more agents overlapped and all stopped.
    wasted_seconds: writing time thrown away in those collisions.
    """

    wanted: tuple[str, ...]
    speaker: str | None
    opened_at: float
    closed_at: float
    collisions: int = 0
    wasted_seconds: float = 0.0


@dataclass
class Discussion:
    """Everything that happened after one human message."""

    message: Message
    rule: str
    bids: dict[str, float]
    rounds: list[Round] = field(default_factory=list)

    @property
    def speakers(self) -> list[str]:
        """Who spoke, in order."""
        return [r.speaker for r in self.rounds if r.speaker is not None]

    @property
    def livelocked(self) -> bool:
        """True when agents kept trying and colliding but nobody could speak."""
        return any(r.speaker is None and r.collisions > 0 for r in self.rounds)

    @property
    def collisions(self) -> int:
        """Collisions over the whole discussion."""
        return sum(r.collisions for r in self.rounds)

    @property
    def wasted_seconds(self) -> float:
        """Writing time thrown away over the whole discussion."""
        return sum(r.wasted_seconds for r in self.rounds)

    def longest_waits(self) -> dict[str, int]:
        """For each agent, the most replies in a row by others while it wanted to speak."""
        longest = {name: 0 for name in self.bids}
        current = dict(longest)
        for r in self.rounds:
            if r.speaker is None:
                continue  # nobody was passed over: nobody spoke
            for name in r.wanted:
                current[name] = 0 if name == r.speaker else current[name] + 1
                longest[name] = max(longest[name], current[name])
        return longest

    def starved(self, after: int) -> list[str]:
        """Agents passed over at least `after` times in a row."""
        if after < 1:
            raise ValueError("after must be at least 1")
        return [name for name, waited in self.longest_waits().items() if waited >= after]


def _wait(rule: str, bid: float, collisions: int, first_try: bool, timing: Timing,
          settings: DiscussionSettings, random: Callable[[], float]) -> float:
    """Seconds an agent waits before trying, on top of its reaction time."""
    wait = 0.0
    if rule in _BY_BID:
        # As in decentral.py: 90% of the window follows the bid, 10% is jitter.
        # An aged bid can pass 1.0; from there on it simply doesn't wait.
        wait = timing.backoff_window * (0.9 * max(0.0, 1 - bid) + 0.1 * random())
    if first_try:
        return wait
    if rule == "fixed-retry":
        return settings.retry_wait
    doublings = min(max(collisions - 1, 0), _MAX_DOUBLINGS)
    return wait + settings.retry_wait * 2**doublings * random()


def _play_round(wanted: Sequence[str], bids: dict[str, float], opened_at: float, rule: str, timing: Timing,
                settings: DiscussionSettings, random: Callable[[], float]) -> Round:
    """Let the agents in wanted compete until one of them posts, or the round stalls."""
    d = timing.sense_delay
    low, high = timing.reaction
    tries = {n: opened_at + low + (high - low) * random()
             + _wait(rule, bids[n], 0, True, timing, settings, random) for n in wanted}
    hits = {n: 0 for n in wanted}
    collisions, wasted = 0, 0.0
    deadline = opened_at + settings.stall_after

    while True:
        first = min(tries.values())
        if first >= deadline:
            return Round(tuple(wanted), None, opened_at, deadline, collisions, wasted)
        # Anyone starting less than d after the first can't have seen it typing yet.
        # Everyone later hears it and holds back.
        starters = [n for n in wanted if tries[n] == first or tries[n] - first < d - _EPSILON]
        if len(starters) == 1:
            low, high = timing.generation
            closed_at = first + low + (high - low) * random()
            return Round(tuple(wanted), starters[0], opened_at, closed_at, collisions, wasted)

        collisions += 1
        stops = {}
        for n in starters:
            hits[n] += 1
            stops[n] = min(tries[m] for m in starters if m != n) + d  # when n sees a rival typing
            wasted += max(0.0, min(stops[n], deadline) - tries[n])  # nothing counts after giving up
        for n in wanted:
            # n sees the floor go quiet d after the last of the others stopped, then waits.
            quiet = max(stop for m, stop in stops.items() if m != n) + d
            if n in stops or tries[n] < quiet:
                tries[n] = quiet + _wait(rule, bids[n], hits[n], False, timing, settings, random)


def simulate_discussion(message: Message, agents: Sequence[Agent], rule: str, timing: Timing,
                        settings: DiscussionSettings, random: Callable[[], float]) -> Discussion:
    """Simulate the discussion one human message starts.

    Each agent bids once, on the human's message: the topic stays the same, and so
    does an agent's interest in it. After every reply, each agent whose bid reaches
    timing.threshold wants the floor again, except the one that just spoke (nobody
    answers itself). That is the philosophers' assumption: they always get hungry
    again. It ends after settings.max_replies replies, when nobody else wants to
    speak, or when a round stalls.
    """
    if rule not in RULES:
        raise ValueError(f"Unknown rule {rule!r}. Choose one of: {', '.join(RULES)}")
    if timing.generation[0] < 2 * timing.sense_delay:
        # Otherwise a reply could be posted before its writer notices the collision.
        raise ValueError("the shortest writing time must be at least twice the sense delay")
    if timing.sense_delay == 0 and settings.retry_wait == 0:
        # Tied agents would retry at the same instant forever, so time would never reach stall_after.
        raise ValueError("sense_delay and retry_wait can't both be 0")
    history = [message]
    bids = {a.name: max(0.0, min(1.0, a.bid(message, history))) for a in agents}
    discussion = Discussion(message, rule, bids)
    passed_over = {name: 0 for name in bids}
    now, last_speaker = 0.0, None

    while len(discussion.rounds) < settings.max_replies:
        wanted = [n for n in bids if bids[n] >= timing.threshold and n != last_speaker]
        if not wanted:
            break
        extra = settings.aging if rule == "bid-aging" else 0.0
        current = {n: bids[n] + extra * passed_over[n] for n in wanted}
        result = _play_round(wanted, current, now, rule, timing, settings, random)
        discussion.rounds.append(result)
        if result.speaker is None:
            break
        for name in wanted:
            passed_over[name] = 0 if name == result.speaker else passed_over[name] + 1
        now, last_speaker = result.closed_at, result.speaker
    return discussion


def discussion_scores(discussions: Sequence[Discussion], starved_after: int = 5) -> dict[str, float | int]:
    """Scores for several discussions under one rule.

    livelock_rate: share of discussions that got stuck.
    starvation_rate: share where some agent was passed over starved_after times in a row.
    longest_wait: the worst such streak anywhere.
    replies: replies posted per discussion.
    collisions, wasted_seconds: per discussion.
    seconds_per_reply: time from a message to the next reply, over rounds that got one.
    fairness_gini: turns across the agents that wanted to speak, averaged over the
        discussions where anyone did. 0 is perfectly even.
    """
    n = len(discussions)
    if n == 0:
        raise ValueError("discussion_scores() needs at least one discussion")
    answered = [r for d in discussions for r in d.rounds if r.speaker is not None]
    shares = []
    for d in discussions:
        if d.speakers:
            wanted = {name for r in d.rounds for name in r.wanted}
            shares.append(gini([d.speakers.count(name) for name in wanted]))
    return {
        "discussions": n,
        "livelock_rate": sum(d.livelocked for d in discussions) / n,
        "starvation_rate": sum(bool(d.starved(starved_after)) for d in discussions) / n,
        "longest_wait": max((w for d in discussions for w in d.longest_waits().values()), default=0),
        "replies": len(answered) / n,
        "collisions": sum(d.collisions for d in discussions) / n,
        "wasted_seconds": sum(d.wasted_seconds for d in discussions) / n,
        "seconds_per_reply": (sum(r.closed_at - r.opened_at for r in answered) / len(answered)
                              if answered else 0.0),
        "fairness_gini": sum(shares) / len(shares) if shares else 0.0,
    }
