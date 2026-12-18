"""Scripted conversations for comparing strategies, and the scores for each run.

A scenario is a list of human messages. Each message says which agents would be
a right answer:
  "expected": ["Marcus"]          only Marcus should answer
  "expected": ["Marcus", "Felix"]   either is fine (one of them, not both)
  "expected": []               nobody should answer (small talk)
  no "expected"                any single agent is fine (an open question)

Part 1 (central referee) runs through run_scenario/evaluate; Part 2 (no referee,
simulated time) through run_timed_scenario/evaluate_timed. Both share the scoring.

Pure logic: no files, no network. The runners in experiments/ do the I/O.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .agents import Agent
from .controller import FloorController
from .decentral import TimedTurn, Timing, simulate_conversation, timing_scores
from .metrics import summarize
from .models import TurnRecord
from .strategies import STRATEGY_NAMES, make_strategy

ANY = None  # an open question: any single agent is a right answer


@dataclass(frozen=True)
class ScriptedTurn:
    """One human message and who should answer it (None means anyone)."""

    text: str
    expected: tuple[str, ...] | None


@dataclass(frozen=True)
class Scenario:
    """A named, ordered list of scripted turns."""

    name: str
    turns: tuple[ScriptedTurn, ...]


def parse_scenarios(data: Any, agent_names: Sequence[str]) -> list[Scenario]:
    """Validate scenario data (already loaded from JSON) and build Scenario objects.

    Raises ValueError naming the scenario and turn at fault, so a typo in the
    JSON file is easy to find.
    """
    if not isinstance(data, dict) or not isinstance(data.get("scenarios"), list) or not data["scenarios"]:
        raise ValueError('The file must hold {"scenarios": [...]} with at least one scenario')

    known = set(agent_names)
    scenarios, seen = [], set()
    for i, raw in enumerate(data["scenarios"], start=1):
        where = f"scenario {i}"
        if not isinstance(raw, dict):
            raise ValueError(f"{where}: must be an object")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where}: needs a name")
        where = f"scenario {name!r}"
        if name in seen:
            raise ValueError(f"{where}: the name is used twice")
        seen.add(name)
        raw_turns = raw.get("turns")
        if not isinstance(raw_turns, list) or not raw_turns:
            raise ValueError(f"{where}: needs at least one turn")

        turns = []
        for j, turn in enumerate(raw_turns, start=1):
            at = f"{where}, turn {j}"
            if not isinstance(turn, dict) or not isinstance(turn.get("text"), str) or not turn["text"].strip():
                raise ValueError(f"{at}: needs a non-empty text")
            expected = turn.get("expected", ANY)
            if expected is not ANY:
                if not isinstance(expected, list) or not all(isinstance(n, str) for n in expected):
                    raise ValueError(f"{at}: expected must be a list of agent names")
                unknown = sorted(set(expected) - known)
                if unknown:
                    raise ValueError(f"{at}: unknown agents {unknown}")
                expected = tuple(expected)
            turns.append(ScriptedTurn(turn["text"], expected))
        scenarios.append(Scenario(name, tuple(turns)))
    return scenarios


def run_scenario(scenario: Scenario, agents: Sequence[Agent], strategy_name: str,
                 random: Callable[[], float]) -> list[TurnRecord]:
    """Play every turn through a fresh controller and return its turn records."""
    controller = FloorController(agents, make_strategy(strategy_name, random=random))
    for turn in scenario.turns:
        controller.post(turn.text)
    return controller.records


def turn_is_right(record: TurnRecord, turn: ScriptedTurn) -> bool:
    """Did the floor go where the script says it should?

    Silence is right only when expected is []. Otherwise exactly one agent must
    speak, and it must be one of the expected agents (or anyone for an open question).
    """
    if turn.expected == ():
        return not record.speakers
    if len(record.speakers) != 1:
        return False
    return turn.expected is ANY or record.speakers[0] in turn.expected


def evaluate(records: Sequence[TurnRecord], scenario: Scenario,
             agent_names: Sequence[str]) -> dict[str, float | int]:
    """Scores for one run of one scenario.

    accuracy: share of turns where turn_is_right() holds (higher is better).
    silence_errors: turns that needed an answer but got none.
    unwanted_replies: turns that needed silence but got a reply.
    Plus the overlap, silence, fairness and redundancy metrics from metrics.summarize().
    """
    if len(records) != len(scenario.turns):
        raise ValueError(f"{len(records)} records for {len(scenario.turns)} scripted turns")
    pairs = list(zip(records, scenario.turns))
    summary = summarize(records, agent_names)
    return {
        "turns": len(records),
        "accuracy": sum(turn_is_right(r, t) for r, t in pairs) / len(pairs),
        "silence_errors": sum(1 for r, t in pairs if t.expected != () and not r.speakers),
        "unwanted_replies": sum(1 for r, t in pairs if t.expected == () and r.speakers),
        "overlap_rate": summary["overlap_rate"],
        "silence_rate": summary["silence_rate"],
        "fairness_gini": summary["fairness_gini"],
        "redundancy": summary["redundancy"],
    }


def run_timed_scenario(scenario: Scenario, agents: Sequence[Agent], protocol: str, timing: Timing,
                       random: Callable[[], float]) -> list[TimedTurn]:
    """Part 2: play the scenario with no referee, in simulated time."""
    return simulate_conversation([t.text for t in scenario.turns], agents, protocol, timing, random)


def evaluate_timed(turns: Sequence[TimedTurn], scenario: Scenario,
                   agent_names: Sequence[str]) -> dict[str, float | int]:
    """evaluate() for Part 2 turns, plus waiting time and wasted work from timing_scores()."""
    records = [t.to_record() for t in turns]
    return {**evaluate(records, scenario, agent_names), **timing_scores(turns)}


def summarize_rows(rows: Sequence[dict[str, Any]], strategies: Sequence[str],
                   key: str = "strategy") -> list[dict[str, Any]]:
    """One line per strategy (or per Part 2 protocol, with key="protocol"), best accuracy first.

    accuracy, overlap_rate and silence_rate are weighted by turns, so long scenarios
    count more; error counts, model requests and model failures are totals;
    fairness and redundancy are plain means. For Part 2 rows, the mean wait is
    weighted by answered turns (silent turns have no wait), the worst wait is the
    maximum and wasted work is a total.
    Strategies with no rows are left out.
    """
    summary = []
    for name in strategies:
        mine = [r for r in rows if r[key] == name]
        turns = sum(r["turns"] for r in mine)
        if not turns:
            continue

        def weighted(key: str) -> float:
            return sum(r[key] * r["turns"] for r in mine) / turns

        def total(key: str) -> int:
            return sum(r.get(key, 0) for r in mine)

        line = {
            key: name,
            "turns": turns,
            "accuracy": weighted("accuracy"),
            "overlap_rate": weighted("overlap_rate"),
            "silence_rate": weighted("silence_rate"),
            "silence_errors": total("silence_errors"),
            "unwanted_replies": total("unwanted_replies"),
            "fairness_gini": sum(r["fairness_gini"] for r in mine) / len(mine),
            "redundancy": sum(r["redundancy"] for r in mine) / len(mine),
            "llm_requests": total("llm_requests"),
            "reply_failures": total("reply_failures"),
            "bid_fallbacks": total("bid_fallbacks"),
        }
        if "mean_first_reply_s" in mine[0]:
            answered = total("answered_turns")
            line["answered_turns"] = answered
            line["mean_first_reply_s"] = (
                sum(r["mean_first_reply_s"] * r["answered_turns"] for r in mine) / answered if answered else 0.0
            )
            line["max_first_reply_s"] = max(r["max_first_reply_s"] for r in mine)
            line["wasted_attempts"] = total("wasted_attempts")
            line["wasted_seconds"] = sum(r["wasted_seconds"] for r in mine)
        summary.append(line)
    return sorted(summary, key=lambda s: -s["accuracy"])


def check_strategies(names: Sequence[str]) -> list[str]:
    """Return the names if all are known strategies, else raise ValueError listing the bad ones.

    An empty list (for example --strategies ",") is refused too, so it can't
    produce empty results that look like a successful run.
    """
    if not names:
        raise ValueError("Pick at least one strategy")
    unknown = [n for n in names if n not in STRATEGY_NAMES]
    if unknown:
        raise ValueError(f"Unknown strategies {unknown}. Choose from: {', '.join(STRATEGY_NAMES)}")
    return list(names)
