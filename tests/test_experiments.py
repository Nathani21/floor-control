import csv
import json

import pytest

from experiments import run as runner
from floorcontrol import demo_agents
from floorcontrol.experiments import (
    Scenario,
    ScriptedTurn,
    check_strategies,
    evaluate,
    parse_scenarios,
    run_scenario,
    summarize_rows,
    turn_is_right,
)
from floorcontrol.agents import MockAgent
from floorcontrol.models import Message, TurnRecord

NAMES = ("Marcus", "Julia", "Felix")


def record(speakers):
    return TurnRecord(Message("human", "hi"), None, {}, list(speakers), "test", [f"r{s}" for s in speakers])


def scenario_data(*turns, name="s"):
    return {"scenarios": [{"name": name, "turns": list(turns)}]}


# --- parse_scenarios -------------------------------------------------------


def test_parse_reads_expected_forms():
    data = scenario_data(
        {"text": "Marcus, hi", "expected": ["Marcus"]},
        {"text": "hello", "expected": []},
        {"text": "anyone?"},
    )
    (scenario,) = parse_scenarios(data, NAMES)
    assert scenario.turns == (
        ScriptedTurn("Marcus, hi", ("Marcus",)),
        ScriptedTurn("hello", ()),
        ScriptedTurn("anyone?", None),
    )


@pytest.mark.parametrize(
    "data, message",
    [
        ([], "at least one scenario"),
        ({"scenarios": []}, "at least one scenario"),
        ({"scenarios": ["x"]}, "scenario 1: must be an object"),
        ({"scenarios": [{"turns": [{"text": "a"}]}]}, "needs a name"),
        (scenario_data(), "at least one turn"),
        (scenario_data({"text": ""}), "turn 1: needs a non-empty text"),
        (scenario_data({"text": "a", "expected": "Marcus"}), "list of agent names"),
        (scenario_data({"text": "a", "expected": ["Zed"]}), "unknown agents ['Zed']"),
        ({"scenarios": [{"name": "s", "turns": [{"text": "a"}]}] * 2}, "used twice"),
    ],
)
def test_parse_rejects_bad_data(data, message):
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        parse_scenarios(data, NAMES)


def test_bundled_scenarios_file_is_valid():
    data = json.loads(runner.DEFAULT_SCENARIOS.read_text(encoding="utf-8"))
    scenarios = parse_scenarios(data, NAMES)
    assert len(scenarios) >= 5
    kinds = {t.expected for s in scenarios for t in s.turns}
    assert () in kinds and None in kinds  # has small talk and open questions


# --- scoring ---------------------------------------------------------------


@pytest.mark.parametrize(
    "expected, speakers, right",
    [
        (("Marcus",), ["Marcus"], True),
        (("Marcus",), ["Julia"], False),
        (("Marcus",), [], False),
        (("Marcus",), ["Marcus", "Julia"], False),  # a collision is never right
        (("Marcus", "Felix"), ["Felix"], True),
        ((), [], True),  # silence was wanted
        ((), ["Marcus"], False),
        (None, ["Julia"], True),  # open question: anyone
        (None, [], False),
        (None, ["Marcus", "Julia", "Felix"], False),
    ],
)
def test_turn_is_right(expected, speakers, right):
    assert turn_is_right(record(speakers), ScriptedTurn("x", expected)) is right


def test_evaluate_counts_errors():
    scenario = Scenario("s", (ScriptedTurn("a", ("Marcus",)), ScriptedTurn("b", ()), ScriptedTurn("c", None)))
    scores = evaluate([record([]), record(["Julia"]), record(["Marcus", "Felix"])], scenario, NAMES)
    assert scores["accuracy"] == 0.0
    assert (scores["silence_errors"], scores["unwanted_replies"]) == (1, 1)
    assert scores["overlap_rate"] == pytest.approx(1 / 3)


def test_evaluate_length_mismatch():
    with pytest.raises(ValueError, match="2 scripted turns"):
        evaluate([record([])], Scenario("s", (ScriptedTurn("a", None),) * 2), NAMES)


def test_run_scenario_bidding_routes_and_stays_quiet():
    scenario = Scenario("s", (ScriptedTurn("my python api has a bug", ("Marcus",)), ScriptedTurn("nice weather", ())))
    records = run_scenario(scenario, demo_agents(), "bidding", random=lambda: 0.5)
    assert evaluate(records, scenario, NAMES)["accuracy"] == 1.0


@pytest.mark.parametrize("strategy", ["no-control", "round-robin", "addressee-first", "bidding",
                                      "fair-bidding", "random-backoff"])
def test_run_scenario_with_no_agents_is_all_silence(strategy):
    scenario = Scenario("s", (ScriptedTurn("python bug", None), ScriptedTurn("hello", ())))
    records = run_scenario(scenario, [], strategy, random=lambda: 0.5)
    assert [r.speakers for r in records] == [[], []]
    assert evaluate(records, scenario, [])["silence_errors"] == 1


def test_run_scenario_tie_goes_to_first_listed_agent():
    twins = [MockAgent("Marcus", "x", ("python", "bug")), MockAgent("Bea", "y", ("python", "bug"))]
    scenario = Scenario("s", (ScriptedTurn("python bug", ("Marcus",)),))
    records = run_scenario(scenario, twins, "bidding", random=lambda: 0.5)
    assert records[0].speakers == ["Marcus"]


def test_check_strategies():
    assert check_strategies(["bidding"]) == ["bidding"]
    with pytest.raises(ValueError, match="chaos"):
        check_strategies(["bidding", "chaos"])
    with pytest.raises(ValueError, match="at least one"):
        check_strategies([])


# --- runner ----------------------------------------------------------------


def test_estimate_requests():
    # 10 turns: no-control = 3 replies a turn; bidding with llm bids = 3 bids + 1 reply
    assert runner.estimate_requests(10, ["no-control"], 1, 3, "keywords") == 30
    assert runner.estimate_requests(10, ["bidding"], 2, 3, "llm") == 80
    assert runner.estimate_requests(10, ["round-robin"], 1, 3, "llm") == 10  # never asks for bids
    # random-backoff can let every agent speak when delays collide
    assert runner.estimate_requests(10, ["random-backoff"], 1, 3, "keywords") == 30


def test_summary_totals_failures_and_weights_accuracy():
    base = {"overlap_rate": 0, "silence_rate": 0, "silence_errors": 0, "unwanted_replies": 0,
            "fairness_gini": 0, "redundancy": 0, "llm_requests": 2}
    rows = [
        {**base, "strategy": "a", "turns": 3, "accuracy": 1.0, "reply_failures": 1, "bid_fallbacks": 0},
        {**base, "strategy": "a", "turns": 1, "accuracy": 0.0, "reply_failures": 0, "bid_fallbacks": 2},
    ]
    (line,) = summarize_rows(rows, ["a", "missing"])
    assert line["accuracy"] == pytest.approx(0.75)  # weighted by turns, not 0.5
    assert (line["reply_failures"], line["bid_fallbacks"], line["llm_requests"]) == (1, 2, 4)


def test_summary_puts_best_accuracy_first():
    rows = [
        {"strategy": "a", "turns": 2, "accuracy": 0.5, "overlap_rate": 0, "silence_rate": 0, "silence_errors": 1,
         "unwanted_replies": 0, "fairness_gini": 0, "redundancy": 0, "llm_requests": 0},
        {"strategy": "b", "turns": 2, "accuracy": 1.0, "overlap_rate": 0, "silence_rate": 0, "silence_errors": 0,
         "unwanted_replies": 0, "fairness_gini": 0, "redundancy": 0, "llm_requests": 0},
    ]
    assert [s["strategy"] for s in summarize_rows(rows, ["a", "b"])] == ["b", "a"]


def test_mock_run_writes_csv_and_summary(tmp_path, capsys):
    out = tmp_path / "res" / "results.csv"
    assert runner.main(["--runs", "2", "--strategies", "no-control,bidding", "--out", str(out)]) == 0

    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 5 * 2  # runs × scenarios × strategies
    assert {r["strategy"] for r in rows} == {"no-control", "bidding"}
    assert "| bidding |" in (tmp_path / "res" / "summary.md").read_text(encoding="utf-8")
    assert "Saved 20 rows" in capsys.readouterr().out


def test_mock_runs_are_repeatable(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    runner.main(["--runs", "1", "--out", str(a)])
    runner.main(["--runs", "1", "--out", str(b)])
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


def test_bidding_beats_no_control_on_overlap(tmp_path):
    out = tmp_path / "r.csv"
    runner.main(["--runs", "1", "--strategies", "no-control,bidding", "--out", str(out)])
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    overlap = {s: sum(float(r["overlap_rate"]) for r in rows if r["strategy"] == s) for s in ("no-control", "bidding")}
    assert overlap["bidding"] < overlap["no-control"]


@pytest.mark.parametrize(
    "args, message",
    [
        (["--strategies", "chaos"], "Unknown strategies"),
        (["--strategies", " , "], "at least one strategy"),
        (["--scenarios", "missing.json"], "Error"),
    ],
)
def test_bad_input_exits_with_2(args, message, tmp_path, capsys):
    assert runner.main([*args, "--out", str(tmp_path / "r.csv")]) == 2
    assert message in capsys.readouterr().err


def test_llm_run_needs_a_key(tmp_path, capsys):
    assert runner.main(["--agents", "llm", "--out", str(tmp_path / "r.csv")], environ={}) == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_large_llm_run_asks_first_and_can_be_cancelled(tmp_path, capsys):
    code = runner.main(["--agents", "llm", "--out", str(tmp_path / "r.csv")],
                       environ={"OPENROUTER_API_KEY": "k"}, ask=lambda prompt: "n")
    assert code == 1
    assert "Cancelled" in capsys.readouterr().out
    assert not (tmp_path / "r.csv").exists()


class FakeClient:
    """Stands in for OpenRouter: answers every request with `answer`, or raises it."""

    model = "fake/model"

    def __init__(self, answer="A real-looking reply."):
        self.answer = answer
        self.requests_made = 0
        self.max_requests = 0

    def complete(self, messages, max_tokens=300, temperature=0.7):
        self.requests_made += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def llm_run(tmp_path, monkeypatch, fake, turns, extra=(), ask=None):
    """Run the CLI in LLM mode against a fake client and a small scenario file."""
    from app import llm

    monkeypatch.setattr(llm, "client_from_env", lambda environ=None: fake)
    scenarios = tmp_path / "s.json"
    scenarios.write_text(json.dumps(scenario_data(*turns)), encoding="utf-8")
    out = tmp_path / "r.csv"
    asked = []

    def record_ask(prompt):
        asked.append(prompt)
        return ask or "y"

    code = runner.main(["--agents", "llm", "--runs", "1", "--scenarios", str(scenarios), "--out", str(out),
                        *extra], environ={}, ask=record_ask)
    rows = list(csv.DictReader(out.open(encoding="utf-8"))) if out.exists() else []
    return code, rows, asked


def test_llm_run_uses_the_client(tmp_path, monkeypatch):
    fake = FakeClient()
    code, (row,), _ = llm_run(tmp_path, monkeypatch, fake, [{"text": "Marcus, my python bug", "expected": ["Marcus"]}],
                              ["--strategies", "bidding"])
    assert code == 0
    assert (row["accuracy"], row["llm_requests"], row["reply_failures"]) == ("1.0", "1", "0")


@pytest.mark.parametrize("turns, asks", [(40, False), (41, True)])
def test_llm_run_asks_only_above_40_requests(tmp_path, monkeypatch, turns, asks):
    # round-robin with keyword bids = 1 request per turn, so the estimate equals the turn count
    code, _, asked = llm_run(tmp_path, monkeypatch, FakeClient(), [{"text": f"hi {i}"} for i in range(turns)],
                             ["--strategies", "round-robin"])
    assert code == 0
    assert bool(asked) is asks


def test_failed_replies_are_reported_not_hidden(tmp_path, monkeypatch, capsys):
    from app.llm import LLMError

    fake = FakeClient(LLMError("rate limit reached"))
    code, (row,), _ = llm_run(tmp_path, monkeypatch, fake, [{"text": "Marcus, my python bug", "expected": ["Marcus"]}],
                              ["--strategies", "bidding"])
    assert code == 3
    assert row["accuracy"] == "1.0"  # the floor went to Marcus...
    assert row["reply_failures"] == "1"  # ...but her reply failed, and the row says so
    out = capsys.readouterr().out
    assert "WARNING: 1 model replies failed" in out
    assert "WARNING" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_bid_fallbacks_are_counted(tmp_path, monkeypatch, capsys):
    fake = FakeClient("no idea")  # not a number, so every model bid falls back to keywords
    code, (row,), _ = llm_run(tmp_path, monkeypatch, fake, [{"text": "my python bug"}],
                              ["--strategies", "bidding", "--bid-mode", "llm"])
    assert code == 0
    assert row["bid_fallbacks"] == "3"
    assert "3 model bids fell back to keyword bids" in capsys.readouterr().out
