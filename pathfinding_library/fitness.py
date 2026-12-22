"""Developer-weighted linear fitness scoring.

Scores must already be normalized to 0–100, where higher is better.
Weights express the developer's priorities on a scale of 1–100.
"""

from math import isfinite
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
    weights: Mapping[str, float], scores: Mapping[str, float]
) -> float:
    """F_actual = sum(w_i * x_i). Higher is better."""
    _validate(weights, 1, "weights")
    _validate(scores, 0, "scores")

    if weights.keys() != scores.keys():
        raise ValueError("Weights and scores must contain the same metrics")

    return sum(weights[name] * scores[name] for name in weights)


def theoretical_fitness(weights: Mapping[str, float]) -> float:
    """F_theoretical = 100 * sum(w_i)."""
    _validate(weights, 1, "weights")
    return 100 * sum(weights.values())


def fitness_gap(
    weights: Mapping[str, float], scores: Mapping[str, float]
) -> float:
    """Delta F = F_theoretical - F_actual. Lower is better."""
    actual = actual_fitness(weights, scores)
    return theoretical_fitness(weights) - actual
