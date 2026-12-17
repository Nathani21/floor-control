import pytest

from floorcontrol import FloorController, MockAgent, demo_agents, make_strategy
from floorcontrol.models import HUMAN
from floorcontrol.strategies import Bidding, NoControl


def make_controller(strategy_name="bidding"):
    return FloorController(demo_agents(), make_strategy(strategy_name, random=lambda: 0.5))


def test_no_control_reproduces_the_problem():
    controller = make_controller("no-control")
    replies = controller.post("Hello everyone")
    assert [r.sender for r in replies] == ["Marcus", "Julia", "Felix"]
    assert controller.records[0].collision is True


def test_bidding_routes_to_the_expert():
    controller = make_controller("bidding")
    replies = controller.post("My python api has a bug")
    assert [r.sender for r in replies] == ["Marcus"]
    assert controller.records[0].collision is False


def test_bidding_stays_silent_on_small_talk():
    controller = make_controller("bidding")
    assert controller.post("nice weather today") == []
    assert controller.records[0].speakers == []


def test_addressed_agent_answers_even_off_topic():
    controller = make_controller("bidding")
    replies = controller.post("Felix, my python code has a bug")
    assert [r.sender for r in replies] == ["Felix"]
    assert controller.records[0].addressee == "Felix"


def test_history_holds_messages_and_replies_in_order():
    controller = make_controller("round-robin")
    controller.post("first")
    controller.post("second")
    assert [m.sender for m in controller.history] == [HUMAN, "Marcus", HUMAN, "Julia"]


def test_reply_texts_are_recorded_in_speaker_order():
    controller = make_controller("no-control")
    replies = controller.post("Hello everyone")
    assert controller.records[0].replies == [r.text for r in replies]


def test_bids_are_recorded_only_when_used():
    controller = make_controller("round-robin")
    controller.post("python bug")
    assert controller.records[0].bids == {}

    controller = make_controller("bidding")
    controller.post("python bug")
    assert set(controller.records[0].bids) == {"Marcus", "Julia", "Felix"}


def test_bids_are_requested_once_per_turn():
    calls = []

    class CountingAgent(MockAgent):
        def bid(self, message, history):
            calls.append(self.name)
            return super().bid(message, history)

    agents = [CountingAgent("Marcus", "x", ("python",)), CountingAgent("Julia", "y")]

    class AskTwice(Bidding):
        def choose(self, turn):
            turn.get_bids()
            return super().choose(turn)

    FloorController(agents, AskTwice()).post("python")
    assert calls == ["Marcus", "Julia"]


def test_bids_are_clamped_to_0_1():
    class Wild(MockAgent):
        def bid(self, message, history):
            return 7.0 if self.name == "Marcus" else -3.0

    controller = FloorController([Wild("Marcus", "x"), Wild("Julia", "y")], Bidding())
    controller.post("anything")
    assert controller.records[0].bids == {"Marcus": 1.0, "Julia": 0.0}


def test_fair_bidding_spreads_turns():
    controller = make_controller("fair-bidding")
    speakers = [controller.post("python code bug")[0].sender for _ in range(3)]
    # Marcus bids 1.0, Julia and Felix 0.1. Penalties: Marcus 1.0 -> 0.8 -> 0.6, still the winner,
    # and the fairness penalty never lets a 0.1 bid pass the threshold.
    assert speakers == ["Marcus", "Marcus", "Marcus"]
    assert controller.post("diet and sleep and pain")[0].sender == "Julia"


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_message_rejected(text):
    with pytest.raises(ValueError, match="empty"):
        make_controller().post(text)


def test_duplicate_agent_names_rejected():
    with pytest.raises(ValueError, match="unique"):
        FloorController([MockAgent("Marcus", "x"), MockAgent("marcus", "y")], NoControl())


def test_reserved_name_rejected():
    with pytest.raises(ValueError, match="reserved"):
        FloorController([MockAgent("Human", "x")], NoControl())


def test_strategy_choosing_unknown_agent_is_an_error():
    class Rogue:
        name = "rogue"

        def choose(self, turn):
            return ["Zed"]

    with pytest.raises(ValueError, match="unknown agents"):
        FloorController(demo_agents(), Rogue()).post("hi")
