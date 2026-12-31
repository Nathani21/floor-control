"""Part 3: agents replying to each other. Which rules livelock, and which starve someone?

    python -m experiments.discuss
        every rule, 8 topics, 100 runs; writes results/discuss.csv (one row per
        discussion) and results/discuss_summary.md
    python -m experiments.discuss --sense-delay 0.05
        the same with agents that see each other typing sooner

No model is called: agents are offline mocks and time is simulated, so runs are
free, instant and repeatable with the same --seed.
"""

import argparse
import csv
import json
import random as random_module
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from floorcontrol import HUMAN, Message, generalist_agents
from floorcontrol.decentral import Timing
from floorcontrol.discussion import RULES, Discussion, DiscussionSettings, discussion_scores, simulate_discussion

HERE = Path(__file__).parent
DEFAULT_TOPICS = HERE / "discussion_topics.json"
DEFAULT_OUT = Path("results") / "discuss.csv"
COLUMNS = ("run", "rule", "topic", "livelocked", "starved", "longest_wait", "replies", "collisions",
           "wasted_seconds", "speakers")


def parse_topics(data: Any) -> list[str]:
    """Check topic data (already loaded from JSON): {"topics": [...]}, non-empty texts, no repeats."""
    topics = data.get("topics") if isinstance(data, dict) else None
    if not isinstance(topics, list) or not topics:
        raise ValueError('The file must hold {"topics": [...]} with at least one topic')
    for i, topic in enumerate(topics, start=1):
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(f"topic {i}: must be a non-empty text")
    if len(set(topics)) != len(topics):
        raise ValueError("a topic is listed more than once")
    return topics


def check_rules(names: Sequence[str]) -> list[str]:
    """Return the names if all are known rules and none repeats, else raise ValueError."""
    if not names:
        raise ValueError("Pick at least one rule")
    unknown = [n for n in names if n not in RULES]
    if unknown:
        raise ValueError(f"Unknown rules {unknown}. Choose from: {', '.join(RULES)}")
    if len(set(names)) != len(names):
        raise ValueError("A rule is listed more than once")
    return list(names)


def run_all(topics: Sequence[str], rules: Sequence[str], runs: int, seed: int, timing: Timing,
            settings: DiscussionSettings) -> list[tuple[int, Discussion]]:
    """Every run x topic x rule, as (run number, discussion)."""
    agents = generalist_agents()
    results = []
    for run in range(1, runs + 1):
        for topic in topics:
            for rule in rules:
                rng = random_module.Random(f"{seed}-{run}-{topic}-{rule}")
                results.append((run, simulate_discussion(Message(HUMAN, topic), agents, rule, timing,
                                                         settings, rng.random)))
    return results


def to_row(run: int, d: Discussion, starved_after: int) -> dict[str, Any]:
    """One discussion as a CSV row."""
    return {
        "run": run, "rule": d.rule, "topic": d.message.text, "livelocked": int(d.livelocked),
        "starved": " ".join(d.starved(starved_after)), "longest_wait": max(d.longest_waits().values()),
        "replies": len(d.speakers), "collisions": d.collisions, "wasted_seconds": round(d.wasted_seconds, 4),
        "speakers": " ".join(d.speakers),
    }


def format_table(scores: Sequence[tuple[str, dict]]) -> str:
    """The rule comparison as a Markdown table."""
    lines = [
        "| Rule | Livelocked | Starved someone | Longest wait (replies) | Replies | Collisions "
        "| Seconds per reply | Fairness (Gini) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rule, s in scores:
        pace = f"{s['seconds_per_reply']:.2f}" if s["replies"] else "-"
        fairness = f"{s['fairness_gini']:.2f}" if s["replies"] else "-"
        lines.append(
            f"| {rule} | {s['livelock_rate']:.1%} | {s['starvation_rate']:.1%} | {s['longest_wait']} | "
            f"{s['replies']:.1f} | {s['collisions']:.1f} | {pace} | {fairness} |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    defaults = DiscussionSettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", default=",".join(RULES), help="comma-separated, default: all four")
    parser.add_argument("--runs", type=int, default=100, help="repeat everything this many times (default 100)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sense-delay", type=float, default=Timing().sense_delay,
                        help="seconds before others see someone typing (default 0.3)")
    parser.add_argument("--retry-wait", type=float, default=defaults.retry_wait,
                        help="seconds to wait after a collision (default 1.0)")
    parser.add_argument("--aging", type=float, default=defaults.aging,
                        help="bid-aging: bid added each time an agent is passed over (default 0.1)")
    parser.add_argument("--max-replies", type=int, default=defaults.max_replies,
                        help="end a discussion after this many replies (default 12)")
    parser.add_argument("--starved-after", type=int, default=5,
                        help="replies in a row by others that count as starvation (default 5)")
    parser.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.starved_after < 1:
        parser.error("--starved-after must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point. Exit codes: 0 ok, 2 bad input."""
    args = parse_args(argv)
    try:
        rules = check_rules([r.strip() for r in args.rules.split(",") if r.strip()])
        timing = Timing(sense_delay=args.sense_delay)
        settings = DiscussionSettings(retry_wait=args.retry_wait, aging=args.aging, max_replies=args.max_replies)
        topics = parse_topics(json.loads(args.topics.read_text(encoding="utf-8")))
        results = run_all(topics, rules, args.runs, args.seed, timing, settings)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    scores = [(rule, discussion_scores([d for _, d in results if d.rule == rule], args.starved_after))
              for rule in rules]
    header = (f"{len(topics)} topics, {args.runs} runs, seed {args.seed}; up to {settings.max_replies} replies, "
              f"sense delay {timing.sense_delay} s, retry wait {settings.retry_wait} s, aging {settings.aging}; "
              f"livelocked = nobody got the floor for {settings.stall_after:g} s, "
              f"starved = passed over {args.starved_after}+ times in a row")
    table = format_table(scores)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(to_row(run, d, args.starved_after) for run, d in results)
    summary_path = args.out.with_name(args.out.stem + "_summary.md")
    summary_path.write_text(f"{header}\n\n{table}\n", encoding="utf-8")
    print(f"\n{header}\n\n{table}\n\nSaved {len(results)} rows to {args.out} and the table to {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
