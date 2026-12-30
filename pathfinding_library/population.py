"""Random expressions and trial scoring. No selection or reproduction here."""
from random import Random

from .budget import run_trial
from .expressions import InvalidPriority, OPERATORS, evaluate
from .fitness import pathfinding_fitness

BASELINES = ("g", ("+", "g", "h"), ("+", "g", ("*", 2, "h")), "h")


def _random_tree(rng, depth):
    if depth and rng.random() < 0.5:
        return (rng.choice(tuple(OPERATORS)), _random_tree(rng, depth - 1),
                _random_tree(rng, depth - 1))
    kind = rng.randrange(5)
    if kind < 2:
        return ("g", "h")[kind]
    if kind == 2:
        return rng.randint(-10, 10)
    if kind == 4:
        return rng.choice((0.5, 1))
    return rng.uniform(-10, 10)


def valid_candidate(expression):
    """Screen common start, interior and goal inputs. Runtime checks still apply."""
    try:
        for g, h in ((0, 1), (1, 1), (2, 3), (1, 0)):
            evaluate(expression, {"g": g, "h": h})
    except (ArithmeticError, ValueError, KeyError, TypeError):
        return False
    return True


def initialize_population(*, seed: int, size=100, max_depth=8, seed_baselines=True):
    """Keep duplicates and constants. Depth counts edges, including for seeds."""
    if type(seed) is not int or type(size) is not int or size < len(BASELINES):
        raise ValueError("Supply an integer seed and size >= 4")
    if type(max_depth) is not int or not 2 <= max_depth <= 12:
        raise ValueError("Use a depth from 2 to 12")
    rng = Random(seed)
    population = list(BASELINES) if seed_baselines else []
    while len(population) < size:
        candidate = _random_tree(rng, max_depth)
        if valid_candidate(candidate):
            population.append(candidate)
    return population


def score_candidate(expression, maps, *, bytecode_budget, weights,
                    memory_score=None, mode="compiled", excess_penalty=2.0):
    """Return None for invalid math, zero credit for each unsuccessful trial.

    maps contains (grid, optimal_cost) pairs from generate_map. If memory
    has positive weight, provide memory_score(grid, expression) returning
    a normalized 0..100 score from a separate measurement.
    """
    if weights.get("memory_efficiency") and memory_score is None:
        raise ValueError("Supply memory_score or set memory_efficiency to zero")
    if not valid_candidate(expression):
        return None
    trials = []
    for grid, optimal in maps:
        try:
            trial = run_trial(grid, expression, bytecode_budget, mode=mode)
        except (ArithmeticError, InvalidPriority):
            return None
        if trial.cost is None:
            trials.append(None)
            continue
        trials.append({
            "optimality": 100 * (optimal / trial.cost) if trial.cost else 100,
            "bytecode_efficiency": 100 * (1 - trial.bytecodes / bytecode_budget),
            "memory_efficiency": (memory_score(grid, expression)
                                  if weights["memory_efficiency"] else 0),
        })
    return pathfinding_fitness(weights, trials, excess_penalty=excess_penalty)
