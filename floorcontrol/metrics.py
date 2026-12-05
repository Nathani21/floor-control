"""Measure how well a strategy managed the floor, from the controller's turn records.

All functions are pure: they read a list of TurnRecord and return numbers.
Each returns 0.0 (not an error) when there is nothing to measure.
"""

from collections.abc import Sequence
from itertools import combinations

from .agents import tokenize
from .models import TurnRecord


def overlap_rate(records: Sequence[TurnRecord]) -> float:
    """Share of turns where two or more agents spoke at once (0.0 to 1.0). Lower is better."""
    if not records:
        return 0.0
    return sum(1 for r in records if r.collision) / len(records)


def silence_rate(records: Sequence[TurnRecord]) -> float:
    """Share of turns where no agent spoke (0.0 to 1.0).

    Not good or bad on its own: silence is right for small talk and wrong for a question.
    silence_errors() judges it against what each turn needed.
    """
    if not records:
        return 0.0
    return sum(1 for r in records if not r.speakers) / len(records)


def silence_errors(records: Sequence[TurnRecord], needs_answer: Sequence[bool]) -> int:
    """Turns that needed an answer but got none.

    needs_answer has one flag per record, set by the person who wrote the scenario.
    """
    if len(records) != len(needs_answer):
        raise ValueError(
            f"needs_answer has {len(needs_answer)} flags for {len(records)} turns; they must match"
        )
    return sum(1 for r, needed in zip(records, needs_answer) if needed and not r.speakers)


def turns_per_agent(records: Sequence[TurnRecord], agent_names: Sequence[str]) -> dict[str, int]:
    """How many times each agent spoke, including agents that never did (0)."""
    counts = {name: 0 for name in agent_names}
    for record in records:
        for speaker in record.speakers:
            if speaker in counts:
                counts[speaker] += 1
    return counts


def gini(values: Sequence[float]) -> float:
    """Gini coefficient: 0.0 when all values are equal, close to 1.0 when one holds everything.

    Uses the mean absolute difference: sum |x_i - x_j| / (2 * n^2 * mean).
    Negative values are rejected because a turn count can't be negative.
    """
    if any(v < 0 for v in values):
        raise ValueError("gini() needs values that are zero or more")
    n = len(values)
    total = sum(values)
    if n == 0 or total == 0:
        return 0.0
    diff_sum = sum(abs(a - b) for a in values for b in values)
    return diff_sum / (2 * n * total)


def fairness_gini(records: Sequence[TurnRecord], agent_names: Sequence[str]) -> float:
    """Gini coefficient of turns across agents. 0.0 is perfectly fair. Lower is fairer."""
    return gini(list(turns_per_agent(records, agent_names).values()))


def jaccard(a: str, b: str) -> float:
    """Word overlap between two texts: shared words / all words (0.0 to 1.0)."""
    words_a, words_b = tokenize(a), tokenize(b)
    if not words_a and not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def redundancy(records: Sequence[TurnRecord]) -> float:
    """Average word overlap between replies given to the same message. Lower is better.

    Only turns with two or more replies count. A simple stand-in for embedding
    similarity, which a later PR can swap in.
    """
    scores = []
    for record in records:
        if len(record.replies) < 2:
            continue
        pairs = list(combinations(record.replies, 2))
        scores.append(sum(jaccard(a, b) for a, b in pairs) / len(pairs))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def summarize(records: Sequence[TurnRecord], agent_names: Sequence[str]) -> dict[str, object]:
    """All metrics for one conversation, ready to print or save as a CSV row."""
    return {
        "turns": len(records),
        "overlap_rate": overlap_rate(records),
        "silence_rate": silence_rate(records),
        "fairness_gini": fairness_gini(records, agent_names),
        "redundancy": redundancy(records),
        "turns_per_agent": turns_per_agent(records, agent_names),
    }
