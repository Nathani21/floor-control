"""Part 2: compare the no-referee protocols in simulated time.

    python -m experiments.part2
        every protocol, generalist agents, 20 runs; writes results/part2.csv
        and results/part2_summary.md
    python -m experiments.part2 --sweep sense-delay --values 0,0.1,0.3,0.6,1.0
        repeats everything for each value and writes results/part2_sweep.csv and
        results/part2_sweep.md: how collisions, waiting and waste change with it

No model is called: agents are offline mocks and time is simulated, so runs are
free, instant and repeatable with the same --seed.
"""

import argparse
import csv
import json
import math
import random as random_module
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from floorcontrol import demo_agents, generalist_agents
from floorcontrol.decentral import PROTOCOLS, Timing
from floorcontrol.experiments import evaluate_timed, parse_scenarios, run_timed_scenario, summarize_rows

HERE = Path(__file__).parent
DEFAULT_SCENARIOS = HERE / "generalist_scenarios.json"
DEFAULT_OUT = Path("results") / "part2.csv"
SWEEPS = {"sense-delay": "sense_delay", "backoff-window": "backoff_window"}
COLUMNS = ("accuracy", "overlap_rate", "silence_errors", "unwanted_replies", "answered_turns", "mean_first_reply_s",
           "max_first_reply_s", "wasted_attempts", "wasted_seconds", "fairness_gini", "redundancy")
AGENT_SETS = {"generalists": generalist_agents, "specialists": demo_agents}


def check_protocols(names: Sequence[str]) -> list[str]:
    """Return the names if all are known protocols and none repeats, else raise ValueError.

    A repeated protocol would run twice and double its totals; an empty list
    (for example --protocols ",") would write empty results and look like success.
    """
    if not names:
        raise ValueError("Pick at least one protocol")
    unknown = [n for n in names if n not in PROTOCOLS]
    if unknown:
        raise ValueError(f"Unknown protocols {unknown}. Choose from: {', '.join(PROTOCOLS)}")
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"Protocols listed more than once: {repeated}")
    return list(names)


def parse_values(text: str) -> list[float]:
    """"0,0.1,0.3" -> [0.0, 0.1, 0.3]. Values must be finite, 0 or more, and different."""
    try:
        values = [float(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"--values must be comma-separated numbers, not {text!r}") from None
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("--values needs at least one number, all finite and 0 or more")
    if len(set(values)) != len(values):
        raise ValueError(f"--values lists a value more than once: {text!r}")
    return values


def run_all(scenarios, protocols: Sequence[str], runs: int, seed: int, timing: Timing,
            agent_set: str = "generalists", label: str = "") -> list[dict]:
    """Every run x scenario x protocol under one timing. One dict of scores per combination."""
    rows = []
    for run in range(1, runs + 1):
        for scenario in scenarios:
            for protocol in protocols:
                agents = AGENT_SETS[agent_set]()
                rng = random_module.Random(f"{seed}-{run}-{scenario.name}-{protocol}-{label}")
                turns = run_timed_scenario(scenario, agents, protocol, timing, rng.random)
                scores = evaluate_timed(turns, scenario, [a.name for a in agents])
                rows.append({"run": run, "scenario": scenario.name, "protocol": protocol, **scores})
    return rows


def format_table(summary: list[dict], runs: int) -> str:
    """The protocol comparison as a Markdown table. Wasted replies are per conversation."""
    lines = [
        "| Protocol | Accuracy | Collisions | Silence errors | Unwanted replies | Avg wait (s) "
        "| Worst wait (s) | Wasted replies / run | Fairness (Gini) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['protocol']} | {s['accuracy']:.0%} | {s['overlap_rate']:.0%} | {s['silence_errors']} | "
            f"{s['unwanted_replies']} | {s['mean_first_reply_s']:.2f} | {s['max_first_reply_s']:.2f} | "
            f"{s['wasted_attempts'] / runs:.1f} | {s['fairness_gini']:.2f} |"
        )
    return "\n".join(lines)


def sweep_tables(points: list[dict], protocols: Sequence[str], values: Sequence[float], parameter: str) -> str:
    """One Markdown table per measure: a row per protocol, a column per swept value."""
    measures = (("overlap_rate", "Collisions", "{:.0%}"), ("mean_first_reply_s", "Avg wait (s)", "{:.2f}"),
                ("wasted_per_run", "Wasted replies per run", "{:.1f}"), ("accuracy", "Accuracy", "{:.0%}"))
    out = []
    for key, title, fmt in measures:
        out.append(f"### {title} by {parameter}\n")
        out.append("| Protocol | " + " | ".join(f"{v:g} s" for v in values) + " |")
        out.append("|---|" + "---|" * len(values))
        for protocol in protocols:
            cells = [fmt.format(p[key]) for v in values for p in points
                     if p["protocol"] == protocol and p["value"] == v]
            out.append(f"| {protocol} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def write_csv(rows: list[dict], path: Path, fields: Sequence[str]) -> None:
    """Save rows (floats rounded to 4 places), creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocols", default=",".join(PROTOCOLS), help="comma-separated, default: all six")
    parser.add_argument("--agents", choices=tuple(AGENT_SETS), default="generalists")
    parser.add_argument("--runs", type=int, default=20, help="repeat everything this many times (default 20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sense-delay", type=float, default=Timing().sense_delay,
                        help="seconds before others see someone typing (default 0.3)")
    parser.add_argument("--backoff-window", type=float, default=Timing().backoff_window,
                        help="longest backoff wait in seconds (default 2.0)")
    parser.add_argument("--sweep", choices=tuple(SWEEPS), help="repeat for each of --values")
    parser.add_argument("--values", default="0,0.1,0.3,0.6,1.0", help="values for --sweep, in seconds")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point. Exit codes: 0 ok, 2 bad input."""
    args = parse_args(argv)
    try:
        protocols = check_protocols([p.strip() for p in args.protocols.split(",") if p.strip()])
        timing = Timing(sense_delay=args.sense_delay, backoff_window=args.backoff_window)
        values = parse_values(args.values) if args.sweep else []
        agents = AGENT_SETS[args.agents]()
        data = json.loads(args.scenarios.read_text(encoding="utf-8"))
        scenarios = parse_scenarios(data, [a.name for a in agents])
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    header = (f"{args.agents}, {len(scenarios)} scenarios, {args.runs} runs, seed {args.seed}; "
              f"reaction {timing.reaction} s, writing {timing.generation} s")

    if not args.sweep:
        rows = run_all(scenarios, protocols, args.runs, args.seed, timing, args.agents)
        table = format_table(summarize_rows(rows, protocols, key="protocol"), args.runs)
        header += f", sense delay {timing.sense_delay} s, backoff window {timing.backoff_window} s"
        write_csv(rows, args.out, ("run", "scenario", "protocol", "turns", *COLUMNS))
        summary_path = args.out.with_name(args.out.stem + "_summary.md")
        summary_path.write_text(f"{header}\n\n{table}\n", encoding="utf-8")
        print(f"\n{header}\n\n{table}\n\nSaved {len(rows)} rows to {args.out} and the table to {summary_path}")
        return 0

    field = SWEEPS[args.sweep]
    points = []
    for value in values:
        swept = replace(timing, **{field: value})
        rows = run_all(scenarios, protocols, args.runs, args.seed, swept, args.agents, label=f"{field}={value}")
        for line in summarize_rows(rows, protocols, key="protocol"):
            points.append({"parameter": field, "value": value, **line,
                           "wasted_per_run": line["wasted_attempts"] / args.runs})
    tables = sweep_tables(points, protocols, values, args.sweep)
    sweep_csv = args.out.with_name(args.out.stem + "_sweep.csv")
    write_csv(points, sweep_csv, ("protocol", "parameter", "value", "turns", *COLUMNS, "wasted_per_run"))
    sweep_md = args.out.with_name(args.out.stem + "_sweep.md")
    sweep_md.write_text(f"{header}\n\n{tables}", encoding="utf-8")
    print(f"\n{header}\n\n{tables}\nSaved {len(points)} points to {sweep_csv} and the tables to {sweep_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
