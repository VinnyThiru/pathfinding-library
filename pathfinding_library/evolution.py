"""Evolve priority expressions with four elites and 96 offspring per round."""
from itertools import combinations
from math import isfinite
from random import Random

from .crossover import crossover
from .mutation import mutate
from .population import initialize_population, score_candidate, valid_candidate
from .training import generate_map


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


def evolve(*, seed, grid_size, cost_range, bytecode_budget, weights,
           generations, maps_per_density=1, memory_score=None):
    """Return (final expression, raw fitness) after generations scored batches.

    The initial population counts as generation one. Each batch contains
    maps_per_density maps at each of five obstacle densities. Both batches
    influence selection, so keep test maps separate. Ties retain input order.
    """
    if type(seed) is not int:
        raise ValueError("Use an integer seed")
    if any(type(n) is not int or n < 1 for n in (generations, maps_per_density)):
        raise ValueError("Generation and map counts must be positive integers")

    # Changing reproduction draws must not change the map sequence.
    map_rng = Random(f"maps:{seed}")
    rng = Random(f"reproduction:{seed}")

    def batch():
        return tuple(
            generate_map(seed=map_rng.getrandbits(128), size=grid_size,
                         cost_range=cost_range, density=density)
            for density in (0.05, 0.10, 0.15, 0.20, 0.25)
            for _ in range(maps_per_density)
        )

    def score(expr, maps):
        return score_candidate(expr, maps, bytecode_budget=bytecode_budget,
                               weights=weights, memory_score=memory_score)

    population = initialize_population(seed=seed)
    fixed = batch()
    for generation in range(generations):
        fresh = batch()
        scored = []
        for expr in population:
            reference = score(expr, fixed)
            if reference is None:
                continue
            randomized = score(expr, fresh)
            if randomized is None:
                continue
            fitness = 0.75 * reference + 0.25 * randomized
            scored.append((expr, fitness))

        if not scored:
            raise ValueError("No valid candidates in this generation")
        if generation == generations - 1:
            return max(scored, key=lambda pair: pair[1])
        population = next_generation(scored, rng)
