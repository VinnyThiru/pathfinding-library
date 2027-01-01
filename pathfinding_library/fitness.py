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

    # Require the same metric names on both sides so a typo cannot silently
    # drop a developer’s chosen weight.
    if weights.keys() != scores.keys():
        raise ValueError("Weights and scores must contain the same metrics")

    # This is the linear weighted sum. A weight of 30 and a score of 80
    # contribute 2,400 raw points. A weight of zero disables that term.
    return sum(weights[name] * scores[name] for name in weights)


def theoretical_fitness(weights: Mapping[str, int]) -> float:
    """F_theoretical = 100 * sum(w_i)."""
    _validate_weights(weights)
    # Every metric tops out at 100. With weights totaling 100 the raw ceiling
    # is 10,000. Divide raw fitness by the weight sum for a 0–100 score.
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
    # An all-zero profile would tie every formula regardless of performance.
    if not any(weights.values()):
        raise ValueError("Enable at least one metric")


def cost_score(optimality, excess_penalty):
    """Score excess cost relative to the optimum. Zero restores ratio scoring."""
    # Zero is a switch for the old scoring rule. A zero quality score
    # also stays zero, which avoids dividing by zero below.
    if not excess_penalty or not optimality:
        return optimality
    # The input Q is 100 × optimal cost / actual cost. Inverting it gives
    # actual / optimal. Subtract 1 to measure only the extra cost.
    excess = 100 / optimality - 1
    # With penalty 2, a 15% overrun earns 100 × (1 − 2 × 0.15) = 70.
    # max sets a floor of zero once the overrun reaches 50%.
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
        # Count every map before skipping failures. A timeout adds nothing to
        # the totals but still increases the denominator of each average.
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
        # Keep raw Q for the spread calculation so the penalty’s zero floor
        # does not make very different bad paths look equally good.
        optimalities.append(trial["optimality"])
    if not count:
        raise ValueError("At least one trial is required")

    # m / n is the success fraction, e.g. 8 / 10 = 0.8. Multiply by 100
    # only when reporting the success rate as a percentage.
    fraction = len(optimalities) / count
    # Population standard deviation on [0, 100] is at most 50.
    # pstdev measures spread among successes. If their standard deviation
    # is 12, stability is 76. With 80% success, consistency is 0.8 × 76 = 60.8.
    stability = max(0, 100 - 2 * pstdev(optimalities)) if optimalities else 0
    return {
        # ** inserts the three averaged metrics into this dictionary.
        **{key: total / count for key, total in totals.items()},
        "success_rate": 100 * fraction,
        "consistency": stability * fraction,
        # Any failed map makes the worst case zero. Otherwise take the lowest Q.
        "worst_case": min(optimalities) if len(optimalities) == count else 0,
    }


def pathfinding_fitness(weights: Mapping[str, int], trials, *, excess_penalty=0) -> float:
    """Score an entire benchmark using all six named integer weights."""
    if weights.keys() != set(METRICS):
        raise ValueError(f"Expected weights for {METRICS}")
    _validate_weights(weights)
    # Compute all six metrics first, then combine them with the linear weights.
    return actual_fitness(weights, pathfinding_scores(trials, excess_penalty=excess_penalty))
