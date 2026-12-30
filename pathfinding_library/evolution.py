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
    #above expression returns a list of tuples, where each tuple contains an expression and its corresponding fitness score. The list is sorted in descending order based on the fitness scores, so that the candidates with the highest fitness scores are at the front of the list. The function then returns a list of the top four expressions (the elites) from this sorted list.
    return [expr for expr, score in eligible[:4]]
    #the above expression returns a list of the top four expressions (the elites) from this sorted list. python unpacks expr and score then only adds expr to the new list


def _offspring(operator, *args):
    #args collects any number of positional arguments into a tuple when defining a function and unpacks them into individual arguments when calling a function.
    # Retry the same slot so rejection cannot change reproduction quotas.
    for _ in range(100):
        child = operator(*args)
        #Generates a child through either mutation or crossover.
        if valid_candidate(child):
            return child
            #If valid, return immediately and exit the function. Otherwise, try again.
    raise RuntimeError("No valid offspring for this slot after 100 attempts")
    #Only raises an error if all 100 attempts fail.


def next_generation(scored, rng: Random):
    """Carry four elites forward, then generate 72 mutations and 24 crosses.

    Reuse the same seeded Random across generations. The caller evaluates
    the returned population, including runtime checks for invalid math.
    """
    parents = select_elites(scored)
    population = parents.copy()
    # copies the parents list to a new list called population, which will hold the next generation of candidates. This ensures that the original parents list remains unchanged
    for parent in parents:
        for _ in range(18):
            population.append(_offspring(mutate, parent, rng))
    # this for loop generates 18 mutated offspring for each of the four elite parents creating 72 offspring

    for first, second in combinations(parents, 2):
        for _ in range(2):
            population.append(_offspring(crossover, first, second, rng))
            population.append(_offspring(crossover, second, first, rng))
    return population
    # Generates 24 crossover offspring, reversing parent order to cover both directions


def evolve(*, seed, grid_size, cost_range, bytecode_budget, weights,
           generations, maps_per_density=1, memory_score=None,
           patience=10, min_delta=0, history=None, mode="compiled",
           seed_baselines=True, density=None):
    """Return (final expression, raw fitness) after generations scored batches.

    The initial population counts as generation one. Each batch contains
    maps_per_density maps at each selected density. Both batches
    influence selection, so keep test maps separate. Ties retain input order.
    """
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("patience must be a positive integer or None")
    if not isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    if type(seed) is not int:
        raise ValueError("Use an integer seed")
    if any(type(n) is not int or n < 1 for n in (generations, maps_per_density)):
        raise ValueError("Generation and map counts must be positive integers")

    # Changing reproduction draws must not change the map sequence.
    map_rng = Random(f"maps:{seed}")
    rng = Random(f"reproduction:{seed}")

    densities = (0.05, 0.10, 0.15, 0.20, 0.25) if density is None else (density,)

    def batch():
        return tuple(
            generate_map(seed=map_rng.getrandbits(128), size=grid_size,
                         cost_range=cost_range, density=density)
            for density in densities
            for _ in range(maps_per_density)
        )

    def score(expr, maps):
        return score_candidate(expr, maps, bytecode_budget=bytecode_budget,
                               weights=weights, memory_score=memory_score, mode=mode)

    population = initialize_population(seed=seed, seed_baselines=seed_baselines)
    incumbent = None
    stale = 0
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
        winner, best = max(scored, key=lambda pair: pair[1])
        if patience is not None:
            # Compare on identical maps. A new batch can change both scores.
            current = dict(scored).get(incumbent)
            if current is None and incumbent is not None and incumbent not in population:
                a, b = score(incumbent, fixed), score(incumbent, fresh)
                if a is not None and b is not None:
                    current = 0.75 * a + 0.25 * b
            if current is None or best - current > min_delta:
                incumbent, stale = winner, 0
            else:
                stale += 1
                winner, best = incumbent, current
        if history is not None:
            history.append((generation + 1, winner, best, stale))
        if generation + 1 == generations or stale == patience:
            return winner, best
        population = next_generation(scored, rng)
