import csv
import json
import random
from dataclasses import dataclass

import pytest

from experiments import discuss
from floorcontrol import HUMAN, Message, generalist_agents
from floorcontrol.decentral import Timing
from floorcontrol.discussion import (
    RULES,
    Discussion,
    DiscussionSettings,
    Round,
    discussion_scores,
    simulate_discussion,
)

TOPIC = Message(HUMAN, "What should I learn?")
# No spread in reaction or writing time, so timings below are exact.
STEADY = Timing(reaction=(0.5, 0.5), generation=(2.0, 2.0), sense_delay=0.3)


@dataclass
class FixedBid:
    """An agent that always bids the same."""

    name: str
    value: float

    def bid(self, message, history):
        return self.value

    def reply(self, message, history):
        return "ok"


def draws(*values):
    """A random() that returns these values in order, then fails the test."""
    return iter(values).__next__


def equal(*names, bid=0.6):
    return [FixedBid(n, bid) for n in names]


def play(agents, rule, timing=STEADY, rnd=lambda: 0.5, **settings):
    return simulate_discussion(TOPIC, agents, rule, timing, DiscussionSettings(**settings), rnd)


# --- one agent, nobody, the end of a discussion ---------------------------------------


def test_no_agents_or_no_interest_means_no_rounds():
    for agents in ([], equal("A", "B", bid=0.49)):
        result = play(agents, "random-retry")
        assert result.rounds == [] and not result.livelocked


def test_a_bid_exactly_at_the_threshold_wants_the_floor():
    assert play(equal("A", bid=0.5), "fixed-retry").speakers == ["A"]


def test_an_agent_does_not_answer_itself_so_a_lone_agent_speaks_once():
    result = play(equal("A"), "fixed-retry")
    assert result.speakers == ["A"]
    assert result.rounds[0].closed_at == pytest.approx(2.5)  # 0.5 to react, 2.0 to write


def test_max_replies_ends_the_discussion():
    result = play([FixedBid("A", 1.0), FixedBid("B", 0.6)], "bid-first", max_replies=4)
    assert result.speakers == ["A", "B", "A", "B"]


def test_each_round_opens_when_the_last_reply_was_posted():
    rounds = play([FixedBid("A", 1.0), FixedBid("B", 0.6)], "bid-first", max_replies=5).rounds
    assert all(later.opened_at == earlier.closed_at for earlier, later in zip(rounds, rounds[1:]))


# --- livelock -------------------------------------------------------------------------


def test_fixed_retry_livelocks_when_two_agents_start_together():
    result = play(equal("A", "B"), "fixed-retry")
    assert result.livelocked and result.speakers == []
    # Each cycle: 0.3 to notice, 0.3 for the floor to go quiet, 1.0 waiting. First try at 0.5.
    assert result.collisions == 19
    assert result.wasted_seconds == pytest.approx(19 * 2 * 0.3)


def test_fixed_retry_keeps_the_offset_so_a_near_miss_livelocks_too():
    timing = Timing(reaction=(0.0, 1.0), generation=(2.0, 2.0), sense_delay=0.3)
    result = play(equal("A", "B"), "fixed-retry", timing, draws(0.0, 0.2))  # 0.2 s apart, every time
    assert result.livelocked


def test_starting_one_sense_delay_apart_is_not_a_collision():
    timing = Timing(reaction=(0.0, 1.0), generation=(2.0, 2.0), sense_delay=0.3)
    result = play(equal("A", "B"), "fixed-retry", timing, draws(0.0, 0.3, 0.5), max_replies=1)
    assert result.speakers == ["A"] and result.collisions == 0


def test_random_retry_breaks_the_same_tie():
    # reactions, then A waits 0.1 s and B 0.9 s after the collision, then A's writing time
    result = play(equal("A", "B"), "random-retry", rnd=draws(0, 0, 0.1, 0.9, 0), max_replies=1)
    assert result.speakers == ["A"] and result.collisions == 1
    # 0.5 start + 0.3 noticed + 0.3 quiet + 0.1 wait + 2.0 writing
    assert result.rounds[0].closed_at == pytest.approx(3.2)


def test_the_random_range_doubles_after_each_collision():
    # Collide, both draw 0.5 of a 1 s range (collide again), then draw from a 2 s range.
    result = play(equal("A", "B"), "random-retry", rnd=draws(0, 0, 0.5, 0.5, 0.25, 0.75, 0), max_replies=1)
    # 0.5 + (0.6 + 0.5) + (0.6 + 0.25 * 2) + 2.0
    assert result.collisions == 2 and result.rounds[0].closed_at == pytest.approx(4.7)


def test_an_agent_holding_back_waits_until_the_floor_is_quiet():
    # C tries at 0.4: it hears A (0.0) and B (0.1) typing, so it joins the retry instead.
    timing = Timing(reaction=(0.0, 1.0), generation=(2.0, 2.0), sense_delay=0.3)
    rnd = draws(0.0, 0.1, 0.4, 0.9, 0.9, 0.0, 0.0)
    result = play(equal("A", "B", "C"), "random-retry", timing, rnd, max_replies=1)
    # A stopped last, at 0.4; C sees quiet at 0.7 and starts at once.
    assert result.speakers == ["C"] and result.rounds[0].closed_at == pytest.approx(2.7)
    assert result.collisions == 1


def test_no_sense_delay_still_collides_on_an_exact_tie_only():
    timing = Timing(reaction=(0.5, 0.5), generation=(2.0, 2.0), sense_delay=0.0)
    result = play(equal("A", "B"), "fixed-retry", timing)
    assert result.livelocked and result.wasted_seconds == 0.0

def test_writing_after_the_round_is_given_up_is_not_counted():
    # Both start at 0.5 and would stop at 0.8, but the round is given up at 0.6.
    result = play(equal("A", "B"), "fixed-retry", stall_after=0.6)
    assert result.rounds[0].closed_at == pytest.approx(0.6)
    assert result.wasted_seconds == pytest.approx(0.2)


@pytest.mark.parametrize("rule", RULES)
def test_no_sense_delay_and_no_retry_wait_is_refused(rule):
    # Tied agents would retry at the same instant forever and the simulation would hang.
    timing = Timing(reaction=(0.5, 0.5), generation=(2.0, 2.0), sense_delay=0.0)
    with pytest.raises(ValueError, match="can't both be 0"):
        play(equal("A", "B"), rule, timing, retry_wait=0.0)

# --- starvation -----------------------------------------------------------------------

UNEQUAL = [FixedBid("A", 1.0), FixedBid("B", 0.8), FixedBid("C", 0.6)]


def test_bid_first_starves_the_lowest_bidder():
    result = play(UNEQUAL, "bid-first", max_replies=8)
    assert result.speakers == ["A", "B"] * 4
    assert result.longest_waits() == {"A": 0, "B": 1, "C": 8}
    assert result.starved(5) == ["C"] and not result.livelocked


def test_bid_aging_lets_the_lowest_bidder_in():
    result = play(UNEQUAL, "bid-aging", max_replies=12, aging=0.15)
    assert "C" in result.speakers and result.starved(5) == []


def test_zero_aging_is_the_same_as_bid_first():
    first = play(UNEQUAL, "bid-first", max_replies=8)
    aged = play(UNEQUAL, "bid-aging", max_replies=8, aging=0.0)
    assert aged.speakers == first.speakers


def test_the_last_speaker_is_not_counted_as_passed_over():
    rounds = [Round(("A", "B"), "A", 0, 1), Round(("B",), "B", 1, 2), Round(("A",), "A", 2, 3)]
    assert Discussion(TOPIC, "bid-first", {"A": 1, "B": 1}, rounds).longest_waits() == {"A": 0, "B": 1}


def test_a_stalled_round_starves_nobody():
    stuck = Discussion(TOPIC, "fixed-retry", {"A": 1, "B": 1}, [Round(("A", "B"), None, 0, 30, collisions=9)])
    assert stuck.starved(1) == [] and stuck.livelocked


# --- whole runs, settings and scores --------------------------------------------------


@pytest.mark.parametrize("rule", RULES)
def test_runs_are_repeatable_and_nobody_speaks_twice_in_a_row(rule):
    def run():
        return simulate_discussion(TOPIC, generalist_agents(), rule, Timing(), DiscussionSettings(),
                                   random.Random(7).random)

    result = run()
    assert result == run()
    assert all(a != b for a, b in zip(result.speakers, result.speakers[1:]))


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError, match="Unknown rule"):
        play(equal("A"), "shouting")


def test_writing_must_take_at_least_two_sense_delays():
    with pytest.raises(ValueError, match="twice the sense delay"):
        play(equal("A"), "fixed-retry", Timing(generation=(0.5, 1.0), sense_delay=0.3))


@pytest.mark.parametrize("bad", [{"retry_wait": -1}, {"aging": -0.1}, {"stall_after": 0}, {"max_replies": 0},
                                 {"retry_wait": float("nan")}, {"stall_after": float("inf")}])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        DiscussionSettings(**bad)


def test_scores_over_several_discussions():
    bids = {"A": 1, "B": 1}
    stuck = Discussion(TOPIC, "x", bids, [Round(("A", "B"), None, 0, 30, collisions=4, wasted_seconds=2.0)])
    fine = Discussion(TOPIC, "x", bids, [Round(("A", "B"), "A", 0, 3), Round(("B",), "B", 3, 8)])
    scores = discussion_scores([stuck, fine], starved_after=1)
    assert scores["livelock_rate"] == 0.5 and scores["starvation_rate"] == 0.5
    assert scores["replies"] == 1 and scores["collisions"] == 2 and scores["wasted_seconds"] == 1.0
    assert scores["seconds_per_reply"] == pytest.approx(4.0)  # the stalled round has no reply to time
    assert scores["fairness_gini"] == 0.0 and scores["longest_wait"] == 1


def test_scores_need_a_discussion_and_a_sensible_streak():
    with pytest.raises(ValueError):
        discussion_scores([])
    with pytest.raises(ValueError):
        Discussion(TOPIC, "x", {}).starved(0)


# --- the runner -----------------------------------------------------------------------


def test_the_runner_writes_both_files_and_shows_cause_and_cure(tmp_path, capsys):
    out = tmp_path / "new" / "d.csv"
    assert discuss.main(["--runs", "5", "--out", str(out)]) == 0
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 * 8 * 4
    stuck = {rule: sum(int(r["livelocked"]) for r in rows if r["rule"] == rule) for rule in RULES}
    starved = {rule: sum(bool(r["starved"]) for r in rows if r["rule"] == rule) for rule in RULES}
    assert stuck["fixed-retry"] > 0 and stuck["random-retry"] == 0
    assert starved["bid-first"] > starved["bid-aging"]
    assert "| fixed-retry |" in (tmp_path / "new" / "d_summary.md").read_text(encoding="utf-8")
    assert "Saved 160 rows" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [["--rules", ","], ["--rules", "shouting"], ["--rules", "bid-first,bid-first"],
                                   ["--sense-delay", "nan"], ["--sense-delay", "2"], ["--aging", "-1"],
                                   ["--max-replies", "0"], ["--topics", "missing.json"]])
def test_bad_input_exits_with_2_and_writes_nothing(flags, tmp_path, capsys):
    out = tmp_path / "d.csv"
    assert discuss.main(["--runs", "1", "--out", str(out), *flags]) == 2
    assert not out.exists() and "Error:" in capsys.readouterr().err


@pytest.mark.parametrize("data", [[], {}, {"topics": []}, {"topics": [""]}, {"topics": [3]}, {"topics": ["a", "a"]}])
def test_bad_topic_files_are_refused(data):
    with pytest.raises(ValueError):
        discuss.parse_topics(data)


def test_every_shipped_topic_interests_all_three_agents():
    topics = discuss.parse_topics(json.loads(discuss.DEFAULT_TOPICS.read_text(encoding="utf-8")))
    for topic in topics:
        assert all(a.bid(Message(HUMAN, topic), []) >= Timing().threshold for a in generalist_agents())
