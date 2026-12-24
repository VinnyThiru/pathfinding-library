"""Select four elites and produce one generation of 100 candidates."""
from itertools import combinations
from math import isfinite
from random import Random

from .crossover import crossover
from .mutation import mutate
from .population import valid_candidate


def select_elites(scored):
    """Take (expression, fitness) pairs in caller's preferred tie order.

    None means disqualification. Zero is a valid score. Duplicate formulas
    are allowed, so each selected slot represents a population member.
    """
    eligible = [(expr, score) for expr, score in scored
                if score is not None and isfinite(score)]
    if len(eligible) < 4:
        raise ValueError("Four scored candidates are required")
    eligible.sort(key=lambda pair: pair[1], reverse=True)
    return [expr for expr, score in eligible[:4]]


def _offspring(operator, *args):
    # Retry the same slot so rejection cannot change reproduction quotas.
    for _ in range(100):
        child = operator(*args)
        if valid_candidate(child):
            return child
    raise RuntimeError("No valid offspring for this slot after 100 attempts")


def next_generation(scored, rng: Random):
    """Carry four elites forward, then generate 72 mutations and 24 crosses.

    Reuse the same seeded Random across generations. The caller evaluates
    the returned population, including runtime checks for invalid math.
    """
    parents = select_elites(scored)
    population = parents.copy()
    for parent in parents:
        for _ in range(18):
            population.append(_offspring(mutate, parent, rng))

    for first, second in combinations(parents, 2):
        for _ in range(2):
            population.append(_offspring(crossover, first, second, rng))
            population.append(_offspring(crossover, second, first, rng))
    return population
