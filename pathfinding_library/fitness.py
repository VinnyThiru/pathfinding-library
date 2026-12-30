"""Developer-weighted linear fitness scoring.

Scores must already be normalized to 0–100, where higher is better.
Weights express the developer's priorities on a scale of 0–100 (zero disables a metric).
"""

from math import isfinite
from statistics import pstdev
from typing import Mapping


def _validate(values: Mapping[str, float], minimum: float, label: str) -> None:
    if not values:
        raise ValueError(f"{label} cannot be empty")

    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not minimum <= value <= 100
        ):
            raise ValueError(f"{label}[{name!r}] must be between {minimum} and 100")


def actual_fitness(
    weights: Mapping[str, int], scores: Mapping[str, float]
) -> float:
    """F_actual = sum(w_i * x_i). Higher is better."""
    _validate_weights(weights)
    _validate(scores, 0, "scores")

    if weights.keys() != scores.keys():
        raise ValueError("Weights and scores must contain the same metrics")

    return sum(weights[name] * scores[name] for name in weights)


def theoretical_fitness(weights: Mapping[str, int]) -> float:
    """F_theoretical = 100 * sum(w_i)."""
    _validate_weights(weights)
    return 100 * sum(weights.values())


def fitness_gap(
    weights: Mapping[str, int], scores: Mapping[str, float]
) -> float:
    """Delta F = F_theoretical - F_actual. Lower is better."""
    actual = actual_fitness(weights, scores)
    return theoretical_fitness(weights) - actual


METRICS = (
    "optimality", "bytecode_efficiency", "success_rate",
    "memory_efficiency", "consistency", "worst_case",
)


def _validate_weights(weights):
    if not weights or any(type(w) is not int or not 0 <= w <= 100
                          for w in weights.values()):
        raise ValueError("Weights must be integers from 0 to 100")
    if not any(weights.values()):
        raise ValueError("Enable at least one metric")


def cost_score(optimality, excess_penalty):
    """Score excess cost relative to the optimum. Zero restores ratio scoring."""
    if not excess_penalty or not optimality:
        return optimality
    excess = 100 / optimality - 1
    return max(0.0, 100 * (1 - excess_penalty * excess))


def pathfinding_scores(trials, *, excess_penalty=0):
    """Aggregate one candidate's trials. Use None for failure or timeout.

    Each successful trial supplies optimality, bytecode_efficiency and
    memory_efficiency as normalized 0–100 scores. Failures contribute zero
    to each average. Consistency measures optimality stability among
    successes, scaled by the success fraction. Worst case is the lowest
    optimality across all trials. Discard invalid formulas before scoring.
    """
    if not isfinite(excess_penalty) or excess_penalty < 0:
        raise ValueError("excess_penalty must be finite and nonnegative")
    fields = ("optimality", "bytecode_efficiency", "memory_efficiency")
    totals = dict.fromkeys(fields, 0.0)
    optimalities = []
    count = 0
    for trial in trials:
        count += 1
        if trial is None:
            continue
        if trial.keys() != set(fields):
            raise ValueError(f"Expected trial scores for {fields}")
        _validate(trial, 0, "trial")
        for key in fields:
            # Preserve raw optimalities for consistency and worst case.
            totals[key] += (cost_score(trial[key], excess_penalty)
                            if key == "optimality" else trial[key])
        optimalities.append(trial["optimality"])
    if not count:
        raise ValueError("At least one trial is required")

    fraction = len(optimalities) / count
    # Population standard deviation on [0, 100] is at most 50.
    stability = max(0, 100 - 2 * pstdev(optimalities)) if optimalities else 0
    return {
        **{key: total / count for key, total in totals.items()},
        "success_rate": 100 * fraction,
        "consistency": stability * fraction,
        "worst_case": min(optimalities) if len(optimalities) == count else 0,
    }


def pathfinding_fitness(weights: Mapping[str, int], trials, *, excess_penalty=0) -> float:
    """Score an entire benchmark using all six named integer weights."""
    if weights.keys() != set(METRICS):
        raise ValueError(f"Expected weights for {METRICS}")
    _validate_weights(weights)
    return actual_fitness(weights, pathfinding_scores(trials, excess_penalty=excess_penalty))
