import json

import pytest

from app.session import MAX_MESSAGE_CHARS, MAX_TURNS, ChatSession, handle_event
from floorcontrol import STRATEGY_NAMES


def test_info_lists_strategies_and_agents():
    info = ChatSession().info()
    assert info["type"] == "session"
    assert info["strategy"] == "bidding"
    assert info["strategies"] == list(STRATEGY_NAMES)
    assert [a["name"] for a in info["agents"]] == ["Marcus", "Julia", "Felix"]


def test_say_returns_a_turn_event():
    event = ChatSession().say("my python api has a bug")
    assert event["type"] == "turn"
    assert event["speakers"] == ["Marcus"]
    assert event["replies"][0]["sender"] == "Marcus"
    assert event["collision"] is False
    assert set(event["bids"]) == {"Marcus", "Julia", "Felix"}
    assert event["metrics"]["turns"] == 1


def test_turn_event_is_json_serialisable():
    session = ChatSession("no-control")
    json.dumps(session.say("hello everyone"))


def test_reset_clears_history():
    session = ChatSession()
    session.say("python bug")
    session.reset("round-robin")
    assert session.strategy == "round-robin"
    assert session.controller.records == []


def test_random_backoff_is_repeatable_with_a_seed():
    a = ChatSession("random-backoff", seed=1).say("python bug inflation diet")
    b = ChatSession("random-backoff", seed=1).say("python bug inflation diet")
    assert a["speakers"] == b["speakers"]


def test_sessions_do_not_share_history():
    first, second = ChatSession(), ChatSession()
    first.say("python bug")
    assert second.controller.records == []


@pytest.mark.parametrize(
    "event, message",
    [
        ({"type": "say", "text": ""}, "Type a message"),
        ({"type": "say", "text": "   "}, "Type a message"),
        ({"type": "say", "text": 42}, "Type a message"),
        ({"type": "say"}, "Type a message"),
        ({"type": "say", "text": "x" * (MAX_MESSAGE_CHARS + 1)}, "limited"),
        ({"type": "strategy", "name": "chaos"}, "Unknown strategy"),
        ({"type": "strategy"}, "Pick a strategy"),
        ({"type": "dance"}, "Unknown event type"),
        (["not", "a", "dict"], "JSON objects"),
    ],
)
def test_bad_events_return_errors(event, message):
    reply = handle_event(ChatSession(), event)
    assert reply["type"] == "error"
    assert message in reply["message"]


def test_message_at_the_limit_is_accepted():
    reply = handle_event(ChatSession(), {"type": "say", "text": "x" * MAX_MESSAGE_CHARS})
    assert reply["type"] == "turn"


def test_strategy_event_restarts_the_chat():
    session = ChatSession()
    handle_event(session, {"type": "say", "text": "python bug"})
    reply = handle_event(session, {"type": "strategy", "name": "no-control"})
    assert reply["type"] == "session"
    assert reply["strategy"] == "no-control"
    assert session.controller.records == []


def test_turn_limit():
    session = ChatSession("round-robin")
    for _ in range(MAX_TURNS):
        session.say("hi")
    reply = handle_event(session, {"type": "say", "text": "one more"})
    assert reply["type"] == "error"
    assert "Switch strategy" in reply["message"]
