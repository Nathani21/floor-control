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
    turn_is_right,
)
from floorcontrol.models import Message, TurnRecord

NAMES = ("Ada", "Bayo", "Chi")


def record(speakers):
    return TurnRecord(Message("human", "hi"), None, {}, list(speakers), "test", [f"r{s}" for s in speakers])


def scenario_data(*turns, name="s"):
    return {"scenarios": [{"name": name, "turns": list(turns)}]}


# --- parse_scenarios -------------------------------------------------------


def test_parse_reads_expected_forms():
    data = scenario_data(
        {"text": "Ada, hi", "expected": ["Ada"]},
        {"text": "hello", "expected": []},
        {"text": "anyone?"},
    )
    (scenario,) = parse_scenarios(data, NAMES)
    assert scenario.turns == (
        ScriptedTurn("Ada, hi", ("Ada",)),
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
        (scenario_data({"text": "a", "expected": "Ada"}), "list of agent names"),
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
        (("Ada",), ["Ada"], True),
        (("Ada",), ["Bayo"], False),
        (("Ada",), [], False),
        (("Ada",), ["Ada", "Bayo"], False),  # a collision is never right
        (("Ada", "Chi"), ["Chi"], True),
        ((), [], True),  # silence was wanted
        ((), ["Ada"], False),
        (None, ["Bayo"], True),  # open question: anyone
        (None, [], False),
        (None, ["Ada", "Bayo", "Chi"], False),
    ],
)
def test_turn_is_right(expected, speakers, right):
    assert turn_is_right(record(speakers), ScriptedTurn("x", expected)) is right


def test_evaluate_counts_errors():
    scenario = Scenario("s", (ScriptedTurn("a", ("Ada",)), ScriptedTurn("b", ()), ScriptedTurn("c", None)))
    scores = evaluate([record([]), record(["Bayo"]), record(["Ada", "Chi"])], scenario, NAMES)
    assert scores["accuracy"] == 0.0
    assert (scores["silence_errors"], scores["unwanted_replies"]) == (1, 1)
    assert scores["overlap_rate"] == pytest.approx(1 / 3)


def test_evaluate_length_mismatch():
    with pytest.raises(ValueError, match="2 scripted turns"):
        evaluate([record([])], Scenario("s", (ScriptedTurn("a", None),) * 2), NAMES)


def test_run_scenario_bidding_routes_and_stays_quiet():
    scenario = Scenario("s", (ScriptedTurn("my python api has a bug", ("Ada",)), ScriptedTurn("nice weather", ())))
    records = run_scenario(scenario, demo_agents(), "bidding", random=lambda: 0.5)
    assert evaluate(records, scenario, NAMES)["accuracy"] == 1.0


def test_check_strategies():
    assert check_strategies(["bidding"]) == ["bidding"]
    with pytest.raises(ValueError, match="chaos"):
        check_strategies(["bidding", "chaos"])


# --- runner ----------------------------------------------------------------


def test_estimate_requests():
    # 10 turns: no-control = 3 replies a turn; bidding with llm bids = 3 bids + 1 reply
    assert runner.estimate_requests(10, ["no-control"], 1, 3, "keywords") == 30
    assert runner.estimate_requests(10, ["bidding"], 2, 3, "llm") == 80
    assert runner.estimate_requests(10, ["round-robin"], 1, 3, "llm") == 10  # never asks for bids


def test_summary_puts_best_accuracy_first():
    rows = [
        {"strategy": "a", "turns": 2, "accuracy": 0.5, "overlap_rate": 0, "silence_rate": 0, "silence_errors": 1,
         "unwanted_replies": 0, "fairness_gini": 0, "redundancy": 0, "llm_requests": 0},
        {"strategy": "b", "turns": 2, "accuracy": 1.0, "overlap_rate": 0, "silence_rate": 0, "silence_errors": 0,
         "unwanted_replies": 0, "fairness_gini": 0, "redundancy": 0, "llm_requests": 0},
    ]
    assert [s["strategy"] for s in runner.summarize_rows(rows, ["a", "b"])] == ["b", "a"]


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


def test_llm_run_uses_the_client(tmp_path, monkeypatch):
    """A small LLM run with a fake client: every reply and request goes through it."""
    from app import llm

    class FakeClient:
        model = "fake/model"
        max_requests = 0
        requests_made = 0

        def complete(self, messages, max_tokens=300, temperature=0.7):
            self.requests_made += 1
            return "A real-looking reply."

    fake = FakeClient()
    monkeypatch.setattr(llm, "client_from_env", lambda environ=None: fake)
    scenarios = tmp_path / "s.json"
    scenarios.write_text(json.dumps(scenario_data({"text": "Ada, my python bug", "expected": ["Ada"]})))
    out = tmp_path / "r.csv"
    code = runner.main(["--agents", "llm", "--runs", "1", "--strategies", "bidding",
                        "--scenarios", str(scenarios), "--out", str(out)], environ={})
    assert code == 0
    with out.open(encoding="utf-8") as f:
        (row,) = list(csv.DictReader(f))
    assert (row["accuracy"], row["llm_requests"]) == ("1.0", "1")
