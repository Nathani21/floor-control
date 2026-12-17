import pytest

from floorcontrol import FloorController, demo_agents, make_strategy
from floorcontrol.agents import MockAgent, tokenize
from floorcontrol.metrics import (
    fairness_gini,
    gini,
    jaccard,
    overlap_rate,
    redundancy,
    silence_errors,
    silence_rate,
    summarize,
    turns_per_agent,
)
from floorcontrol.models import Message, TurnRecord

NAMES = ("Marcus", "Julia", "Felix")


def record(speakers, replies=None):
    return TurnRecord(
        message=Message("human", "hi"),
        addressee=None,
        bids={},
        speakers=list(speakers),
        strategy="test",
        replies=list(replies if replies is not None else [f"reply from {s}" for s in speakers]),
    )


def test_overlap_rate():
    records = [record(["Marcus"]), record(["Marcus", "Julia"]), record([]), record(["Marcus", "Julia", "Felix"])]
    assert overlap_rate(records) == pytest.approx(0.5)


def test_silence_rate():
    records = [record(["Marcus"]), record([]), record([]), record(["Felix"])]
    assert silence_rate(records) == pytest.approx(0.5)


@pytest.mark.parametrize("metric", [overlap_rate, silence_rate, redundancy])
def test_metrics_on_no_turns_are_zero(metric):
    assert metric([]) == 0.0


def test_silence_errors_counts_only_needed_answers():
    records = [record([]), record([]), record(["Marcus"])]
    assert silence_errors(records, [True, False, True]) == 1


def test_silence_errors_length_mismatch():
    with pytest.raises(ValueError, match="must match"):
        silence_errors([record([])], [True, False])


def test_turns_per_agent_includes_silent_agents():
    records = [record(["Marcus"]), record(["Marcus", "Julia"])]
    assert turns_per_agent(records, NAMES) == {"Marcus": 2, "Julia": 1, "Felix": 0}


def test_turns_per_agent_ignores_unknown_speakers():
    assert turns_per_agent([record(["Zed"])], NAMES) == {"Marcus": 0, "Julia": 0, "Felix": 0}


@pytest.mark.parametrize(
    "values, expected",
    [
        ([3, 3, 3], 0.0),  # perfectly equal
        ([0, 0, 6], 2 / 3),  # one holds everything: (n - 1) / n with n = 3
        ([1, 3], 0.25),  # |1-3| * 2 / (2 * 2 * 4)
        ([], 0.0),
        ([0, 0, 0], 0.0),
    ],
)
def test_gini(values, expected):
    assert gini(values) == pytest.approx(expected)


def test_gini_rejects_negative_values():
    with pytest.raises(ValueError, match="zero or more"):
        gini([1, -1])


def test_fairness_gini_round_robin_is_fair():
    records = [record(["Marcus"]), record(["Julia"]), record(["Felix"])]
    assert fairness_gini(records, NAMES) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("the cat sat", "the cat sat", 1.0),
        ("the cat", "a dog", 0.0),
        ("the cat sat", "the cat ran", 0.5),  # {the, cat} / {the, cat, sat, ran}
        ("", "", 0.0),
        ("Hello, World!", "hello world", 1.0),  # case and punctuation ignored
        ("café", "cafè", 0.0),  # different accents are different words
        ("Café", "café", 1.0),  # accented letters are lowercased too
        ("東京", "東京", 1.0),  # non-Latin words are kept
        ("東京 タワー", "東京 駅", 1 / 3),  # {東京} / {東京, タワー, 駅}
        ("नमस्ते", "नमस्ता", 0.0),  # Hindi vowel signs (combining marks) are kept
        ("café", "café", 1.0),  # precomposed é equals e + combining accent
    ],
)
def test_jaccard(a, b, expected):
    assert jaccard(a, b) == pytest.approx(expected)


def test_redundancy_ignores_single_reply_turns():
    records = [record(["Marcus"], ["unique words here"])]
    assert redundancy(records) == 0.0


def test_redundancy_averages_pairs_then_turns():
    records = [
        record(["Marcus", "Julia"], ["the cat sat", "the cat sat"]),  # 1.0
        record(["Marcus", "Julia", "Felix"], ["a b", "a b", "c d"]),  # pairs 1.0, 0.0, 0.0 -> 1/3
    ]
    assert redundancy(records) == pytest.approx((1.0 + 1 / 3) / 2)


def test_summarize_no_control_vs_bidding():
    messages = ["My python api has a bug", "Is inflation hurting the naira?", "nice weather"]
    results = {}
    for name in ("no-control", "bidding"):
        controller = FloorController(demo_agents(), make_strategy(name))
        for text in messages:
            controller.post(text)
        results[name] = summarize(controller.records, controller.agent_names)

    assert results["no-control"]["overlap_rate"] == pytest.approx(1.0)
    assert results["bidding"]["overlap_rate"] == pytest.approx(0.0)
    assert results["bidding"]["silence_rate"] == pytest.approx(1 / 3)  # small talk
    assert results["bidding"]["turns_per_agent"] == {"Marcus": 1, "Julia": 0, "Felix": 1}
    assert results["no-control"]["redundancy"] > results["bidding"]["redundancy"]
    assert results["bidding"]["turns"] == 3


@pytest.mark.parametrize(
    "text, expected",
    [
        ("python_script", {"python", "script"}),  # underscores separate words
        ("café", {"café"}),
        ("don't stop", {"don't", "stop"}),
        ("don\u2019t stop", {"don't", "stop"}),  # curly apostrophe from phone keyboards
        ("'python' rocks", {"python", "rocks"}),  # quotes around a word are not part of it
        ("!!!' ' ''", set()),  # apostrophes alone are not words
        ("नमस्ते", {"नमस्ते"}),  # one word, marks included
        ("", set()),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def test_snake_case_keyword_still_raises_bid():
    marcus = demo_agents()[0]
    assert marcus.bid(Message("human", "my python_script crashed"), []) == pytest.approx(0.4)


@pytest.mark.parametrize(
    "keyword, text, expected",
    [
        ("python_script", "my python_script crashed", 0.4),  # exact mention
        ("python_script", "this script is in python", 0.4),  # same words, any order
        ("python_script", "my python code crashed", 0.1),  # only half the keyword
        ("Blood Pressure", "my blood pressure is high", 0.4),  # multi-word, case-insensitive
        ("___", "___ anything", 0.1),  # a keyword with no words never matches
        ("!!!'", "'", 0.1),  # nor does one made of punctuation and apostrophes
    ],
)
def test_custom_multi_word_keywords(keyword, text, expected):
    agent = MockAgent("Dee", "tester", (keyword,))
    assert agent.bid(Message("human", text), []) == pytest.approx(expected)
