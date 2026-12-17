import pytest

from floorcontrol.models import Message
from floorcontrol.strategies import (
    STRATEGY_NAMES,
    AddresseeFirst,
    Bidding,
    FairBidding,
    NoControl,
    RandomBackoff,
    RoundRobin,
    Turn,
    make_strategy,
)

NAMES = ("Marcus", "Julia", "Felix")


def make_turn(bids=None, addressee=None, recent=None, names=NAMES):
    calls = []

    def get_bids():
        calls.append(1)
        return dict(bids or {n: 0.0 for n in names})

    turn = Turn(
        message=Message("human", "hello"),
        agent_names=names,
        addressee=addressee,
        recent_speakers=list(recent or []),
        get_bids=get_bids,
    )
    return turn, calls


def sequence(*values):
    """A fake random() that returns the given values in order."""
    it = iter(values)
    return lambda: next(it)


def test_no_control_lets_everyone_speak():
    turn, calls = make_turn()
    assert NoControl().choose(turn) == ["Marcus", "Julia", "Felix"]
    assert calls == []  # never asked for bids


def test_round_robin_cycles_in_order():
    strategy = RoundRobin()
    picks = [strategy.choose(make_turn()[0])[0] for _ in range(4)]
    assert picks == ["Marcus", "Julia", "Felix", "Marcus"]


def test_round_robin_with_no_agents():
    assert RoundRobin().choose(make_turn(names=())[0]) == []


def test_addressee_first_uses_addressee():
    turn, calls = make_turn(addressee="Felix")
    assert AddresseeFirst().choose(turn) == ["Felix"]
    assert calls == []


def test_addressee_first_falls_back_to_round_robin():
    strategy = AddresseeFirst()
    assert strategy.choose(make_turn()[0]) == ["Marcus"]
    assert strategy.choose(make_turn()[0]) == ["Julia"]


def test_bidding_picks_highest_bid():
    turn, _ = make_turn({"Marcus": 0.2, "Julia": 0.9, "Felix": 0.6})
    assert Bidding().choose(turn) == ["Julia"]


def test_bidding_stays_silent_below_threshold():
    turn, _ = make_turn({"Marcus": 0.2, "Julia": 0.4, "Felix": 0.1})
    assert Bidding(threshold=0.5).choose(turn) == []


def test_bidding_threshold_is_inclusive():
    turn, _ = make_turn({"Marcus": 0.5, "Julia": 0.1, "Felix": 0.1})
    assert Bidding(threshold=0.5).choose(turn) == ["Marcus"]


def test_bidding_tie_goes_to_first_listed_agent():
    turn, _ = make_turn({"Marcus": 0.4, "Julia": 0.7, "Felix": 0.7})
    assert Bidding().choose(turn) == ["Julia"]


def test_bidding_addressee_overrides_bids():
    turn, calls = make_turn({"Marcus": 1.0, "Julia": 0.0, "Felix": 0.0}, addressee="Felix")
    assert Bidding().choose(turn) == ["Felix"]
    assert calls == []


def test_fair_bidding_penalises_recent_speaker():
    bids = {"Marcus": 0.8, "Julia": 0.7, "Felix": 0.1}
    turn, _ = make_turn(bids, recent=["Marcus"])
    # Marcus: 0.8 - 0.2 = 0.6 < Julia 0.7
    assert FairBidding(penalty=0.2).choose(turn) == ["Julia"]


def test_fair_bidding_only_counts_the_window():
    bids = {"Marcus": 0.8, "Julia": 0.7, "Felix": 0.1}
    turn, _ = make_turn(bids, recent=["Marcus", "Felix", "Felix", "Felix"])
    # Marcus spoke 4 turns ago, outside a window of 3
    assert FairBidding(window=3).choose(turn) == ["Marcus"]


def test_fair_bidding_can_choose_silence():
    turn, _ = make_turn({"Marcus": 0.6, "Julia": 0.1, "Felix": 0.1}, recent=["Marcus", "Marcus"])
    # Marcus: 0.6 - 0.4 = 0.2, below threshold
    assert FairBidding().choose(turn) == []


def test_backoff_earliest_wins():
    turn, _ = make_turn({"Marcus": 0.9, "Julia": 0.9, "Felix": 0.9})
    strategy = RandomBackoff(random=sequence(0.5, 0.1, 0.9))
    assert strategy.choose(turn) == ["Julia"]


def test_backoff_close_delays_collide():
    turn, _ = make_turn({"Marcus": 0.9, "Julia": 0.9, "Felix": 0.9})
    # 100 ms and 130 ms are within a 50 ms window
    strategy = RandomBackoff(random=sequence(0.13, 0.10, 0.9), collision_window_ms=50)
    assert strategy.choose(turn) == ["Julia", "Marcus"]


def test_backoff_skips_low_bidders():
    turn, _ = make_turn({"Marcus": 0.1, "Julia": 0.9, "Felix": 0.2})
    strategy = RandomBackoff(random=sequence(0.7))  # only Julia draws a delay
    assert strategy.choose(turn) == ["Julia"]


def test_backoff_silent_when_nobody_wants_to_speak():
    turn, _ = make_turn({"Marcus": 0.1, "Julia": 0.1, "Felix": 0.1})
    assert RandomBackoff(random=sequence()).choose(turn) == []


def test_backoff_addressee_answers_at_once():
    turn, _ = make_turn(addressee="Marcus")
    assert RandomBackoff(random=sequence()).choose(turn) == ["Marcus"]


@pytest.mark.parametrize("name", STRATEGY_NAMES)
def test_make_strategy_builds_every_strategy(name):
    assert make_strategy(name, random=lambda: 0.5).name == name


def test_make_strategy_unknown_name():
    with pytest.raises(ValueError, match="Unknown strategy"):
        make_strategy("chaos")


def test_make_strategy_backoff_needs_random():
    with pytest.raises(ValueError, match="random"):
        make_strategy("random-backoff")
