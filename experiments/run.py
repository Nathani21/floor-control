"""Run every scripted scenario through every strategy and save the scores.

Mock agents (free, offline, repeatable):
    python -m experiments.run
LLM agents through OpenRouter (uses your daily quota, so it asks first):
    python -m experiments.run --agents llm --strategies bidding,no-control --runs 1

Writes one CSV row per (run, scenario, strategy) to results/results.csv and
prints a summary table per strategy, also saved as results/summary.md.
"""

import argparse
import csv
import json
import random as random_module
import sys
from collections.abc import Sequence
from pathlib import Path

from floorcontrol import STRATEGY_NAMES, demo_agents
from floorcontrol.experiments import check_strategies, evaluate, parse_scenarios, run_scenario

HERE = Path(__file__).parent
DEFAULT_SCENARIOS = HERE / "scenarios.json"
DEFAULT_OUT = Path("results") / "results.csv"
LLM_CONFIRM_ABOVE = 40  # estimated requests; free OpenRouter models allow 50 a day without credits

SCORES = ("accuracy", "silence_errors", "unwanted_replies", "overlap_rate", "silence_rate",
          "fairness_gini", "redundancy", "llm_requests")


def build_agents(mode: str, client=None, bid_mode: str = "keywords") -> list:
    """Fresh agents for one scenario run: mock agents, or LLM agents sharing one client."""
    mocks = demo_agents()
    if mode == "mock":
        return mocks
    from app.llm_agents import LLMAgent  # only needed (and only importable) for LLM runs

    room = tuple(m.name for m in mocks)
    return [LLMAgent(m.name, m.persona, m.expertise, client, room=room, bid_mode=bid_mode) for m in mocks]


def estimate_requests(turns: int, strategies: Sequence[str], runs: int, agents: int, bid_mode: str) -> int:
    """Rough upper estimate of model requests for an LLM run.

    no-control replies with every agent; the others with at most one. LLM bids add
    one request per agent per turn for the strategies that ask for bids.
    """
    bidders = {"bidding", "fair-bidding", "random-backoff"}
    total = 0
    for name in strategies:
        replies = agents if name == "no-control" else 1
        bids = agents if bid_mode == "llm" and name in bidders else 0
        total += turns * (replies + bids)
    return total * runs


def run_all(scenarios, strategies: Sequence[str], runs: int, seed: int, mode: str = "mock",
            client=None, bid_mode: str = "keywords") -> list[dict]:
    """Every run × scenario × strategy. Returns one dict of scores per combination."""
    rows = []
    for run in range(1, runs + 1):
        for scenario in scenarios:
            for name in strategies:
                agents = build_agents(mode, client, bid_mode)
                rng = random_module.Random(f"{seed}-{run}-{scenario.name}-{name}")
                before = getattr(client, "requests_made", 0)
                records = run_scenario(scenario, agents, name, rng.random)
                scores = evaluate(records, scenario, [a.name for a in agents])
                rows.append({
                    "run": run,
                    "scenario": scenario.name,
                    "strategy": name,
                    **scores,
                    "llm_requests": getattr(client, "requests_made", 0) - before,
                })
    return rows


def summarize_rows(rows: list[dict], strategies: Sequence[str]) -> list[dict]:
    """One line per strategy, best accuracy first.

    accuracy, overlap_rate and silence_rate are weighted by turns (so long scenarios
    count more); errors and requests are totals; fairness and redundancy are plain means.
    """
    summary = []
    for name in strategies:
        mine = [r for r in rows if r["strategy"] == name]
        turns = sum(r["turns"] for r in mine)
        if not turns:
            continue
        weighted = lambda key: sum(r[key] * r["turns"] for r in mine) / turns  # noqa: E731
        summary.append({
            "strategy": name,
            "turns": turns,
            "accuracy": weighted("accuracy"),
            "overlap_rate": weighted("overlap_rate"),
            "silence_rate": weighted("silence_rate"),
            "silence_errors": sum(r["silence_errors"] for r in mine),
            "unwanted_replies": sum(r["unwanted_replies"] for r in mine),
            "fairness_gini": sum(r["fairness_gini"] for r in mine) / len(mine),
            "redundancy": sum(r["redundancy"] for r in mine) / len(mine),
            "llm_requests": sum(r["llm_requests"] for r in mine),
        })
    return sorted(summary, key=lambda s: -s["accuracy"])


def format_table(summary: list[dict]) -> str:
    """The summary as a Markdown table, ready for the README or the report."""
    lines = [
        "| Strategy | Accuracy | Overlap | Silence errors | Unwanted replies | Fairness (Gini) | Redundancy | Model requests |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['strategy']} | {s['accuracy']:.0%} | {s['overlap_rate']:.0%} | {s['silence_errors']} | "
            f"{s['unwanted_replies']} | {s['fairness_gini']:.2f} | {s['redundancy']:.2f} | {s['llm_requests']} |"
        )
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path) -> None:
    """Save every row, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "scenario", "strategy", "turns", *SCORES])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", choices=("mock", "llm"), default="mock")
    parser.add_argument("--strategies", default=",".join(STRATEGY_NAMES),
                        help="comma-separated, default: all six")
    parser.add_argument("--runs", type=int, default=3, help="repeat everything this many times (default 3)")
    parser.add_argument("--seed", type=int, default=42, help="makes random-backoff repeatable")
    parser.add_argument("--bid-mode", choices=("keywords", "llm"), default="keywords",
                        help="LLM runs only: where bids come from")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--yes", action="store_true", help="skip the request-count question for LLM runs")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def main(argv: Sequence[str] | None = None, environ: dict[str, str] | None = None,
         ask=input) -> int:
    """Command-line entry point. Returns the exit code."""
    args = parse_args(argv)
    try:
        strategies = check_strategies([s.strip() for s in args.strategies.split(",") if s.strip()])
        data = json.loads(args.scenarios.read_text(encoding="utf-8"))
        scenarios = parse_scenarios(data, [a.name for a in demo_agents()])
    except (OSError, ValueError) as error:  # missing file, bad JSON, bad scenario, bad strategy
        print(f"Error: {error}", file=sys.stderr)
        return 2

    client = None
    if args.agents == "llm":
        from app.llm import client_from_env

        if environ is None:
            try:
                from dotenv import load_dotenv  # installed with uvicorn[standard]

                load_dotenv()
            except ImportError:
                pass
        client = client_from_env(environ)
        if client is None:
            print("Error: LLM runs need OPENROUTER_API_KEY (in .env or the environment)", file=sys.stderr)
            return 2
        turns = sum(len(s.turns) for s in scenarios)
        estimate = estimate_requests(turns, strategies, args.runs, len(demo_agents()), args.bid_mode)
        client.max_requests = estimate + 10
        print(f"This run makes up to {estimate} model requests with {client.model}.")
        if estimate > LLM_CONFIRM_ABOVE and not args.yes:
            if ask("Free OpenRouter models allow 50 a day without credits. Continue? [y/N] ").strip().lower() != "y":
                print("Cancelled.")
                return 1

    rows = run_all(scenarios, strategies, args.runs, args.seed, args.agents, client, args.bid_mode)
    summary = summarize_rows(rows, strategies)
    table = format_table(summary)
    write_csv(rows, args.out)
    header = f"{args.agents} agents, {len(scenarios)} scenarios, {args.runs} run(s), seed {args.seed}"
    if client is not None:
        header += f", model {client.model}, {args.bid_mode} bids"
    (args.out.parent / "summary.md").write_text(f"{header}\n\n{table}\n", encoding="utf-8")
    print(f"\n{header}\n\n{table}\n\nSaved {len(rows)} rows to {args.out} and the table to "
          f"{args.out.parent / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
