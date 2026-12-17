import random

import pytest

from floorcontrol import GeneralistAgent, Message, MockAgent, generalist_agents
from floorcontrol.agents import looks_like_question
from floorcontrol.decentral import (
    PROTOCOLS,
    Attempt,
    Timing,
    _busy,
    simulate_conversation,
    simulate_turn,
    timing_scores,
)
from floorcontrol.metrics import summarize

# Reaction is drawn from (0, 1), so a random() value of 0.2 means "reacts after 0.2 s".
# Generation is fixed at 2 s, and others see a start 0.3 s later.
TIMING = Timing(reaction=(0.0, 1.0), generation=(2.0, 2.0), sense_delay=0.3, backoff_window=2.0)


def seq(*values):
    """A fake random() returning the given values in order (then 0.0)."""
    it = iter(values)
    return lambda: next(it, 0.0)


def keen(*names):
    """Agents that all bid 0.7 on anything about python."""
    return [MockAgent(n, "x", ("python", "bug")) for n in names]


def turn(protocol, reactions, agents=None, text="python bug", timing=TIMING):
    agents = agents or keen("Marcus", "Julia", "Felix")
    return simulate_turn(Message("human", text), agents, [], protocol, timing, seq(*reactions))


# --- the collision window ---------------------------------------------------


def test_free_for_all_everyone_answers():
    t = turn("free-for-all", [0.2, 0.5, 0.9])
    assert t.speakers == ["Marcus", "Julia", "Felix"]
    assert t.collision and t.first_reply_at == pytest.approx(2.2)


def test_listen_first_quiet_when_someone_is_visibly_typing():
    t = turn("listen-first", [0.2, 0.6, 0.9])  # Julia listens at 0.6, Marcus visible from 0.5
    assert t.speakers == ["Marcus"]


def test_listen_first_collides_inside_the_sense_delay():
    t = turn("listen-first", [0.2, 0.4, 0.9])  # Julia listens at 0.4, Marcus not visible until 0.5
    assert t.speakers == ["Marcus", "Julia"]
    assert t.collision


def test_listen_and_yield_turns_the_collision_into_waste():
    t = turn("listen-and-yield", [0.2, 0.4, 0.9])
    assert t.speakers == ["Marcus"]
    (julia,) = [a for a in t.attempts if a.agent == "Julia"]
    assert julia.yielded_at == pytest.approx(0.5)  # the moment Marcus became visible
    assert (t.wasted_attempts, t.wasted_seconds) == (1, pytest.approx(0.1))


def test_exact_tie_both_yield_and_nobody_answers():
    t = turn("listen-and-yield", [0.5, 0.5], agents=keen("Marcus", "Julia"))
    assert t.speakers == []
    assert t.wasted_attempts == 2


def test_posted_reply_keeps_the_floor_busy():
    timing = Timing(reaction=(0.0, 5.0), generation=(1.0, 1.0), sense_delay=0.3)
    t = turn("listen-first", [0.0, 0.6], agents=keen("Marcus", "Julia"), timing=timing)  # Julia at 3.0, Marcus posted at 1.0
    assert t.speakers == ["Marcus"]


def test_busy_window_of_a_yielded_attempt():
    stopped = Attempt("Marcus", start=0.0, end=5.0, yielded_at=1.0)
    assert not _busy([stopped], 0.2, 0.3)  # not visible yet
    assert _busy([stopped], 0.5, 0.3)  # typing
    assert not _busy([stopped], 1.4, 0.3)  # stopped at 1.0, gone from view at 1.3


def test_late_starter_does_not_yield_to_agents_who_already_stopped():
    # Marcus and Julia tie at 0.2, see each other at 0.5 and both stop; they vanish from view at 0.8.
    # Felix listens at 0.9, hears nothing, answers, and must not yield to the two who gave up.
    t = turn("listen-and-yield", [0.2, 0.2, 0.9])
    assert t.speakers == ["Felix"]
    assert t.wasted_attempts == 2


# --- backoff -----------------------------------------------------------------


def test_bid_backoff_lets_the_keenest_agent_go_first():
    agents = [MockAgent("Marcus", "x", ("python",)), MockAgent("Julia", "y", ("python", "bug"))]
    timing = Timing(reaction=(0.5, 0.5), generation=(2.0, 2.0), threshold=0.4)
    t = simulate_turn(Message("human", "python bug"), agents, [], "bid-backoff", timing, seq(0.0, 0.0))
    # Marcus bids 0.4 -> waits 2 * 0.9 * 0.6 = 1.08 s; Julia bids 0.7 -> waits 2 * 0.9 * 0.3 = 0.54 s
    assert t.speakers == ["Julia"]


class ZeroBidder(MockAgent):
    """Bids exactly 0.0 (MockAgent never goes below 0.1)."""

    def bid(self, message, history):
        return 0.0


def test_bid_backoff_never_waits_longer_than_the_window():
    # A true zero bid at threshold 0.0 (exactly on the boundary) plus the largest jitter is
    # the longest possible wait: 2 * (0.9 + 0.1 * 0.999999) = 1.9999998. The old formula
    # gave 2 * (1 + 0.0999999) = 2.1999998, past the window.
    agents = [ZeroBidder("Marcus", "x")]
    timing = Timing(reaction=(0.0, 0.0), generation=(1.0, 1.0), threshold=0.0, backoff_window=2.0)
    t = simulate_turn(Message("human", "anything"), agents, [], "bid-backoff", timing, seq(0.999999))
    assert t.bids == {"Marcus": 0.0}
    assert t.attempts[0].start == pytest.approx(1.9999998)
    assert t.attempts[0].start <= 2.0


def test_random_backoff_spreads_agents_out():
    # backoff draws first, then reaction: Marcus waits 0.0, Julia 1.0 (0.5 of a 2 s window)
    t = turn("random-backoff", [0.0, 0.2, 0.5, 0.2], agents=keen("Marcus", "Julia"))
    assert t.speakers == ["Marcus"]
    assert t.wasted_attempts == 0  # Julia heard Marcus before starting


# --- the referee, addresses, silence -----------------------------------------


def test_central_waiter_never_collides_but_costs_a_round_trip():
    t = turn("central-waiter", [0.2, 0.6, 0.4])
    assert t.speakers == ["Marcus"]  # all bid 0.7: the tie goes to the first listed
    assert t.attempts[0].start == pytest.approx(0.6 + 2 * 0.3)  # slowest reader + there and back


def test_addressed_agent_answers_alone_even_in_free_for_all():
    t = turn("free-for-all", [0.3], text="Felix, python bug?")
    assert t.speakers == ["Felix"] and t.addressee == "Felix"


def test_addressed_agent_skips_backoff():
    t = turn("random-backoff", [0.3], text="@Julia python bug")
    assert t.attempts[0].start == pytest.approx(0.3)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_nobody_interested_means_silence(protocol):
    t = turn(protocol, [], text="nice weather")
    assert t.attempts == [] and t.first_reply_at is None


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_no_agents(protocol):
    t = simulate_turn(Message("human", "python bug"), [], [], protocol, TIMING, seq())
    assert t.speakers == []


def test_unknown_protocol():
    with pytest.raises(ValueError, match="Unknown protocol"):
        turn("shouting", [])


@pytest.mark.parametrize(
    "kwargs",
    [{"reaction": (1.0, 0.5)}, {"generation": (-1.0, 1.0)}, {"sense_delay": -0.1}, {"backoff_window": -1},
     {"sense_delay": float("nan")}, {"backoff_window": float("inf")}, {"reaction": (0.0, float("nan"))},
     {"threshold": float("nan")}],
)
def test_bad_timing(kwargs):
    with pytest.raises(ValueError):
        Timing(**kwargs)


# --- conversations and scores --------------------------------------------------


def test_conversation_history_and_records_feed_part_1_metrics():
    texts = ["python bug?", "nice weather", "another python bug"]
    turns = simulate_conversation(texts, keen("Marcus", "Julia"), "free-for-all", TIMING, seq())
    records = [t.to_record() for t in turns]
    scores = summarize(records, ["Marcus", "Julia"])
    assert scores["overlap_rate"] == pytest.approx(2 / 3)
    assert scores["silence_rate"] == pytest.approx(1 / 3)


def test_conversation_keeps_replies_so_redundancy_is_measured():
    turns = simulate_conversation(["python bug?"], keen("Marcus", "Julia"), "free-for-all", TIMING, seq())
    assert len(turns[0].replies) == 2
    record = turns[0].to_record()
    assert record.replies == turns[0].replies
    assert summarize([record], ["Marcus", "Julia"])["redundancy"] > 0.5  # identical template replies


def test_concurrent_speakers_only_see_history_from_before_the_turn():
    seen = {}

    class Recorder(MockAgent):
        def reply(self, message, history):
            seen[self.name] = [m.sender for m in history]
            return f"{self.name} says hi"

    agents = [Recorder("Marcus", "x", ("python", "bug")), Recorder("Julia", "y", ("python", "bug"))]
    simulate_conversation(["hello", "python bug?"], agents, "free-for-all", TIMING, seq())
    assert seen["Marcus"] == seen["Julia"] == ["human", "human"]  # not each other's replies


def test_same_seed_same_result():
    texts = ["What should I learn?", "How do I plan my budget?"]

    def run():
        turns = simulate_conversation(texts, generalist_agents(), "random-backoff", Timing(), random.Random(7).random)
        return [(a.agent, a.start, a.end, a.yielded_at) for t in turns for a in t.attempts]

    assert run() == run()


def test_timing_scores():
    turns = [turn("free-for-all", [0.2, 0.5, 0.9]), turn("listen-and-yield", [0.2, 0.4, 0.9]),
             turn("free-for-all", [], text="hello")]
    scores = timing_scores(turns)
    assert scores["mean_first_reply_s"] == pytest.approx(2.2)
    assert scores["max_first_reply_s"] == pytest.approx(2.2)
    assert (scores["wasted_attempts"], scores["wasted_seconds"]) == (1, pytest.approx(0.1))
    assert scores["answered_turns"] == 2  # the "hello" turn had no reply
    assert timing_scores([])["mean_first_reply_s"] == 0.0


def test_collision_detection_prevents_collisions_over_many_runs():
    """The headline trade-off: yielding removes collisions but wastes work."""
    texts = ["What should I learn this year?", "Any advice for my project?", "How do I plan my budget?"]
    rng = random.Random(1)
    results = {}
    for protocol in ("free-for-all", "listen-first", "listen-and-yield"):
        turns = [t for _ in range(100)
                 for t in simulate_conversation(texts, generalist_agents(), protocol, Timing(), rng.random)]
        results[protocol] = (sum(t.collision for t in turns), sum(t.wasted_attempts for t in turns))
    assert results["free-for-all"][0] > results["listen-first"][0] > results["listen-and-yield"][0] == 0
    assert results["listen-and-yield"][1] > 0


# --- generalists ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, question",
    [("What should I learn?", True), ("any tips", True), ("Give me one tip", True), ("nice weather", False),
     ("thanks!", False), ("", False), ("I wonder about it?", True)],
)
def test_looks_like_question(text, question):
    assert looks_like_question(text) is question


def test_generalists_compete_for_open_questions():
    bids = [a.bid(Message("human", "What should I learn this year?"), []) for a in generalist_agents()]
    assert all(b >= 0.5 for b in bids)  # everyone wants the floor


def test_generalist_small_talk_and_own_message():
    marcus = GeneralistAgent("Marcus", "x", ("code",))
    assert marcus.bid(Message("human", "nice weather"), []) == pytest.approx(0.1)
    assert marcus.bid(Message("Marcus", "What about code?"), []) == 0.0
    assert marcus.bid(Message("human", "What about code?"), []) == pytest.approx(0.7)
