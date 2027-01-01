"""Random expressions and trial scoring. No selection or reproduction here."""
from random import Random

from .budget import run_trial
from .expressions import InvalidPriority, OPERATORS, evaluate
from .fitness import pathfinding_fitness

# In order: Dijkstra, A*, Weighted A* with weight 2, and Greedy.
# These formulas also serve as references when benchmarking.
BASELINES = ("g", ("+", "g", "h"), ("+", "g", ("*", 2, "h")), "h")


def _random_tree(rng, depth):
    # With depth remaining, flip a coin. A branch needs two smaller trees.
    # At depth zero we must choose a number or variable and stop growing.
    if depth and rng.random() < 0.5:
        return (rng.choice(tuple(OPERATORS)), _random_tree(rng, depth - 1),
                _random_tree(rng, depth - 1))
    # Five equally likely categories: g, h, integer, random float, small constant.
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
        # Try a start (g = 0), two interior cases and a goal (h = 0).
        # Passing these examples cannot rule out division by zero later.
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
    # With seeding off, h can still appear naturally in a random draw.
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
    # Memory measurement is optional and supplied by the caller. A positive
    # weight needs a measurement function to make that metric meaningful.
    if weights.get("memory_efficiency") and memory_score is None:
        raise ValueError("Supply memory_score or set memory_efficiency to zero")
    if not valid_candidate(expression):
        return None
    trials = []
    for grid, optimal in maps:
        try:
            # Each map gets the full budget. Unused instructions do not carry over.
            trial = run_trial(grid, expression, bytecode_budget, mode=mode)
        # One invalid calculation disqualifies this formula across the batch.
        except (ArithmeticError, InvalidPriority):
            return None
        if trial.cost is None:
            # A timeout is a failed map. Keep evaluating the formula on the others.
            trials.append(None)
            continue
        # For example, a route costing 125 against an optimum of 100 earns a
        # raw quality of 80. fitness.py then applies the excess-cost penalty.
        trials.append({
            "optimality": 100 * (optimal / trial.cost) if trial.cost else 100,
            # Spending 60,000 out of 100,000 leaves 40% of the budget unused.
            "bytecode_efficiency": 100 * (1 - trial.bytecodes / bytecode_budget),
            "memory_efficiency": (memory_score(grid, expression)
                                  if weights["memory_efficiency"] else 0),
        })
    return pathfinding_fitness(weights, trials, excess_penalty=excess_penalty)
