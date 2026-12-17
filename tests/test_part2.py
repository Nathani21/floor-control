import csv
import json

import pytest

from experiments import part2
from floorcontrol import generalist_agents
from floorcontrol.decentral import PROTOCOLS, Timing
from floorcontrol.experiments import (
    Scenario,
    ScriptedTurn,
    evaluate_timed,
    parse_scenarios,
    run_timed_scenario,
    summarize_rows,
)

NAMES = ["Marcus", "Julia", "Felix"]


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- pure scoring ------------------------------------------------------------------


def test_evaluate_timed_adds_waiting_and_waste():
    scenario = Scenario("s", (ScriptedTurn("What should I learn?", None), ScriptedTurn("lol", ())))
    turns = run_timed_scenario(scenario, generalist_agents(), "free-for-all", Timing(), lambda: 0.5)
    scores = evaluate_timed(turns, scenario, NAMES)
    assert scores["overlap_rate"] == pytest.approx(0.5)  # everyone answered the question, nobody the "lol"
    assert scores["unwanted_replies"] == 0
    assert scores["mean_first_reply_s"] > 0 and scores["wasted_attempts"] == 0


TIMED = {"overlap_rate": 0, "silence_rate": 0, "silence_errors": 0, "unwanted_replies": 0,
         "fairness_gini": 0, "redundancy": 0, "accuracy": 1.0, "wasted_seconds": 0.5, "protocol": "p"}


def test_summarize_rows_by_protocol_with_timing():
    rows = [
        {**TIMED, "turns": 1, "answered_turns": 1, "mean_first_reply_s": 2.0, "max_first_reply_s": 2.0,
         "wasted_attempts": 1},
        {**TIMED, "turns": 3, "answered_turns": 3, "mean_first_reply_s": 4.0, "max_first_reply_s": 5.0,
         "wasted_attempts": 2},
    ]
    (line,) = summarize_rows(rows, ["p"], key="protocol")
    assert line["protocol"] == "p"
    assert line["mean_first_reply_s"] == pytest.approx(3.5)  # (2*1 + 4*3) / 4
    assert line["max_first_reply_s"] == 5.0
    assert (line["wasted_attempts"], line["wasted_seconds"]) == (3, pytest.approx(1.0))


def test_mean_wait_ignores_silent_turns_when_combining():
    """CodeRabbit's example: a reply at 2 s in one scenario, a silent turn in another."""
    rows = [
        {**TIMED, "turns": 1, "answered_turns": 1, "mean_first_reply_s": 2.0, "max_first_reply_s": 2.0,
         "wasted_attempts": 0},
        {**TIMED, "turns": 1, "answered_turns": 0, "mean_first_reply_s": 0.0, "max_first_reply_s": 0.0,
         "wasted_attempts": 0},
    ]
    (line,) = summarize_rows(rows, ["p"], key="protocol")
    assert line["mean_first_reply_s"] == pytest.approx(2.0)  # not 1.0
    assert line["answered_turns"] == 1


def test_mean_wait_is_zero_when_everything_was_silent():
    row = {**TIMED, "turns": 2, "answered_turns": 0, "mean_first_reply_s": 0.0, "max_first_reply_s": 0.0,
           "wasted_attempts": 0}
    assert summarize_rows([row], ["p"], key="protocol")[0]["mean_first_reply_s"] == 0.0


def test_part1_rows_have_no_timing_columns():
    row = {"strategy": "s", "turns": 1, "accuracy": 1.0, "overlap_rate": 0, "silence_rate": 0,
           "silence_errors": 0, "unwanted_replies": 0, "fairness_gini": 0, "redundancy": 0}
    assert "mean_first_reply_s" not in summarize_rows([row], ["s"])[0]


def test_bundled_generalist_scenarios_are_valid():
    data = json.loads(part2.DEFAULT_SCENARIOS.read_text(encoding="utf-8"))
    scenarios = parse_scenarios(data, NAMES)
    kinds = {t.expected for s in scenarios for t in s.turns}
    assert None in kinds and () in kinds  # open questions and small talk


# --- input checks ----------------------------------------------------------------------


def test_check_protocols():
    assert part2.check_protocols(["bid-backoff"]) == ["bid-backoff"]
    with pytest.raises(ValueError, match="shouting"):
        part2.check_protocols(["bid-backoff", "shouting"])
    with pytest.raises(ValueError, match="more than once"):
        part2.check_protocols(["bid-backoff", "central-waiter", "bid-backoff"])
    with pytest.raises(ValueError, match="at least one"):
        part2.check_protocols([])


@pytest.mark.parametrize("text, values", [("0,0.1, 1", [0.0, 0.1, 1.0]), ("2", [2.0])])
def test_parse_values(text, values):
    assert part2.parse_values(text) == values


@pytest.mark.parametrize("text", ["", "a,b", "0,-1", "nan", "0,inf", "0,0", "0.3,0.30"])
def test_parse_values_rejects(text):
    with pytest.raises(ValueError):
        part2.parse_values(text)


@pytest.mark.parametrize(
    "args, message",
    [
        (["--protocols", "shouting"], "Unknown protocols"),
        (["--sweep", "sense-delay", "--values", "x"], "--values"),
        (["--sense-delay", "-1"], "can't be negative"),
        (["--sense-delay", "nan"], "finite"),
        (["--backoff-window", "inf"], "finite"),
        (["--protocols", "free-for-all,free-for-all"], "more than once"),
        (["--protocols", " , "], "at least one protocol"),
        (["--sweep", "backoff-window", "--values", "0,0"], "more than once"),
        (["--scenarios", "missing.json"], "Error"),
    ],
)
def test_bad_input_exits_with_2(args, message, tmp_path, capsys):
    assert part2.main([*args, "--runs", "1", "--out", str(tmp_path / "p.csv")]) == 2
    assert message in capsys.readouterr().err


# --- the runner ---------------------------------------------------------------------------


def test_comparison_run_writes_rows_and_summary(tmp_path, capsys):
    out = tmp_path / "part2.csv"
    assert part2.main(["--runs", "2", "--out", str(out)]) == 0
    rows = read_csv(out)
    assert len(rows) == 2 * 4 * len(PROTOCOLS)  # runs x scenarios x protocols
    summary = (tmp_path / "part2_summary.md").read_text(encoding="utf-8")
    assert all(f"| {p} |" in summary for p in PROTOCOLS)
    assert "Saved 48 rows" in capsys.readouterr().out


def test_comparison_is_repeatable(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    part2.main(["--runs", "2", "--out", str(a)])
    part2.main(["--runs", "2", "--out", str(b)])
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


def test_headline_result(tmp_path):
    """Without listening everyone talks over each other; yielding and the referee prevent it."""
    out = tmp_path / "p.csv"
    part2.main(["--runs", "5", "--out", str(out)])
    rows = read_csv(out)

    def collisions(protocol):
        return sum(float(r["overlap_rate"]) * int(r["turns"]) for r in rows if r["protocol"] == protocol)

    assert collisions("free-for-all") > collisions("listen-first") > 0
    for protocol in ("listen-and-yield", "random-backoff", "bid-backoff", "central-waiter"):
        assert collisions(protocol) == 0


def test_specialists_can_run_part2_too(tmp_path):
    assert part2.main(["--agents", "specialists", "--runs", "1", "--out", str(tmp_path / "p.csv")]) == 0


def test_sense_delay_sweep(tmp_path):
    out = tmp_path / "part2.csv"
    code = part2.main(["--sweep", "sense-delay", "--values", "0,0.3,1.0", "--runs", "5",
                       "--protocols", "listen-first,central-waiter", "--out", str(out)])
    assert code == 0
    points = read_csv(tmp_path / "part2_sweep.csv")
    assert len(points) == 3 * 2

    def at(protocol, key):
        return [float(p[key]) for p in points if p["protocol"] == protocol]

    listen = at("listen-first", "overlap_rate")
    assert listen[0] == 0 and listen[0] <= listen[1] <= listen[2]  # instant visibility = no blind spot
    waiter = at("central-waiter", "mean_first_reply_s")
    assert waiter[0] < waiter[1] < waiter[2]  # every round trip to the referee costs 2 x the delay
    assert "### Collisions by sense-delay" in (tmp_path / "part2_sweep.md").read_text(encoding="utf-8")


def test_backoff_window_sweep(tmp_path):
    out = tmp_path / "part2.csv"
    code = part2.main(["--sweep", "backoff-window", "--values", "0,4", "--runs", "5",
                       "--protocols", "random-backoff", "--out", str(out)])
    assert code == 0
    points = read_csv(tmp_path / "part2_sweep.csv")
    no_window, wide = (float(p["wasted_per_run"]) for p in points)
    assert wide < no_window  # spreading agents out means fewer abandoned replies
