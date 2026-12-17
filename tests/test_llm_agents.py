import pytest

from app.llm import LLMError
from app.llm_agents import LLMAgent, parse_bid
from app.session import ChatSession, handle_event
from floorcontrol import Message


class FakeClient:
    """Answers with queued replies (or raises), and records every prompt."""

    def __init__(self, *answers, model="fake/model"):
        self.answers = list(answers)
        self.prompts = []
        self.requests_made = 0
        self.model = model

    def complete(self, messages, max_tokens=300, temperature=0.7):
        self.requests_made += 1
        self.prompts.append(messages)
        answer = self.answers.pop(0) if self.answers else "ok"
        if isinstance(answer, Exception):
            raise answer
        return answer


def agent(client, bid_mode="keywords"):
    return LLMAgent("Marcus", "software engineer", ("python", "bug"), client, ("Marcus", "Julia", "Felix"), bid_mode)


HISTORY = [Message("human", "hello"), Message("Julia", "hi there"), Message("human", "my python code has a bug")]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.8", 0.8),
        (".8", 0.8),  # no leading zero
        ("Score: .35", 0.35),
        ("Score: 0.35", 0.35),
        ("1", 1.0),
        ("0", 0.0),
        ("75", 0.75),
        ("750", 1.0),
        ("nope", 0.42),
    ],
)
def test_parse_bid(text, expected):
    assert parse_bid(text, fallback=0.42) == pytest.approx(expected)


def test_keyword_bids_make_no_model_requests():
    client = FakeClient()
    assert agent(client).bid(HISTORY[-1], HISTORY) == pytest.approx(0.7)  # python + bug
    assert client.requests_made == 0


def test_llm_bid_uses_the_model_score():
    client = FakeClient("0.9")
    assert agent(client, "llm").bid(HISTORY[-1], HISTORY) == pytest.approx(0.9)
    assert "my python code has a bug" in client.prompts[0][1]["content"]


@pytest.mark.parametrize("answer", ["no idea", LLMError("rate limit")])
def test_llm_bid_falls_back_to_keywords(answer):
    assert agent(FakeClient(answer), "llm").bid(HISTORY[-1], HISTORY) == pytest.approx(0.7)


def test_failures_and_fallbacks_are_counted():
    a = agent(FakeClient("no idea", LLMError("down"), LLMError("down")), "llm")
    a.bid(HISTORY[-1], HISTORY)  # not a number
    a.bid(HISTORY[-1], HISTORY)  # error
    a.reply(HISTORY[-1], HISTORY)  # error
    assert (a.bid_fallbacks, a.reply_failures) == (2, 1)


def test_successful_calls_count_nothing():
    a = agent(FakeClient("0.9", "Fine."), "llm")
    a.bid(HISTORY[-1], HISTORY)
    a.reply(HISTORY[-1], HISTORY)
    assert (a.bid_fallbacks, a.reply_failures) == (0, 0)


def test_never_bids_on_own_message():
    client = FakeClient("1.0")
    assert agent(client, "llm").bid(Message("Marcus", "python bug"), HISTORY) == 0.0
    assert client.requests_made == 0


def test_reply_prompt_has_persona_room_and_history():
    client = FakeClient("Try printing the variable first.")
    assert agent(client).reply(HISTORY[-1], HISTORY) == "Try printing the variable first."
    system, user = client.prompts[0]
    assert "You are Marcus, a software engineer" in system["content"]
    assert "Julia, Felix" in system["content"]
    assert "Julia: hi there" in user["content"]


def test_reply_strips_a_leading_own_name():
    assert agent(FakeClient("Marcus: Check line 3.")).reply(HISTORY[-1], HISTORY) == "Check line 3."


def test_reply_on_error_is_a_note_not_a_crash():
    text = agent(FakeClient(LLMError("rate limit reached"))).reply(HISTORY[-1], HISTORY)
    assert text == "[Marcus could not reply: rate limit reached]"


def test_bad_bid_mode_rejected():
    with pytest.raises(ValueError, match="bid_mode"):
        agent(FakeClient(), "vibes")


def test_session_without_key_cannot_switch_to_llm():
    session = ChatSession()
    assert session.info()["llm_available"] is False
    reply = handle_event(session, {"type": "agents", "mode": "llm"})
    assert reply["type"] == "error"
    assert "OPENROUTER_API_KEY" in reply["message"]


def test_session_llm_mode_round_trip():
    client = FakeClient("Restart the server.")
    session = ChatSession(llm_client=client)
    info = handle_event(session, {"type": "agents", "mode": "llm"})
    assert (info["agent_mode"], info["llm_model"], info["llm_available"]) == ("llm", "fake/model", True)

    turn = handle_event(session, {"type": "say", "text": "my python api has a bug"})
    assert turn["speakers"] == ["Marcus"]  # keyword bids pick Marcus for free
    assert turn["replies"] == [{"sender": "Marcus", "text": "Restart the server."}]
    assert (turn["llm_requests_this_turn"], turn["llm_requests_total"]) == (1, 1)


def test_session_llm_bids_cost_one_request_per_agent():
    client = FakeClient("0.9", "0.1", "0.1", "Marcus's reply")
    session = ChatSession(llm_client=client, bid_mode="llm")
    session.set_agent_mode("llm")
    turn = session.say("anything at all")
    assert turn["speakers"] == ["Marcus"]
    assert turn["llm_requests_this_turn"] == 4  # 3 bids + 1 reply


def test_switching_back_to_mock_uses_no_requests():
    client = FakeClient()
    session = ChatSession(llm_client=client)
    session.set_agent_mode("llm")
    session.set_agent_mode("mock")
    session.say("python bug")
    assert client.requests_made == 0


def test_unknown_agent_mode():
    reply = handle_event(ChatSession(), {"type": "agents", "mode": "robots"})
    assert reply["type"] == "error"
