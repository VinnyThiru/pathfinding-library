"""Evolve priority expressions with four elites, 81 offspring and 15 immigrants per round."""
# Start at evolve() below for the full experiment. The helpers above it
# choose parents, then build the next generation from those parents.
from itertools import combinations
from math import isfinite
from random import Random

from .crossover import crossover
from .compiler import prepare
from .behavior import diverse_parents, frontiers, tree_size
from .expressions import InvalidPriority
from .mutation import mutate
from .population import _random_tree, initialize_population, score_candidate, valid_candidate
from .training import generate_map


def priority_order(expr):
    """Sample relative priorities including ties. Equal samples are not a proof."""
    fn = prepare(expr)
    # Try all 6 × 7 combinations. The inner loop runs through h for each g.
    values = [fn(g, h) for g in (1, 2, 5, 20, 100, 500)
              for h in (0, 1, 2, 5, 20, 80, 158)]
    # Replace values by their positions in sorted order. For example,
    # [8, 2, 8] becomes [1, 0, 1]. Multiplying by 2 gives the same ranks.
    ranks = {value: i for i, value in enumerate(sorted(set(values)))}
    return tuple(ranks[value] for value in values)


def select_elites(scored, *, parent_history=None, selection="tree",
                  probes=(), similarity_threshold=0.90):
    """Rank valid candidates stably and retain four distinct expression trees."""
    if selection not in ("tree", "order", "behavior"):
        raise ValueError("selection must be tree, order or behavior")
    # Read this as “for every formula and score, keep the pair if the score
    # exists and is finite.” A score of zero is valid. None disqualifies it.
    eligible = [(expr, score) for expr, score in scored
                if score is not None and isfinite(score)]
    # pair[1] is fitness. Higher scores come first and ties keep their order.
    eligible.sort(key=lambda pair: pair[1], reverse=True)
    # Behavior mode compares next-node choices on shared frontiers.
    if selection == "behavior":
        return diverse_parents(eligible, tuple(probes), similarity_threshold, parent_history)
    # Skip copies and keep scanning down the ranking until four slots are full.
    chosen = []
    seen = set()
    orders = set()
    # Count from 1 so a saved rank matches its position on the leaderboard.
    for rank, (expr, score) in enumerate(eligible, start=1):
        if expr in seen:
            continue
        seen.add(expr)
        # Order mode compares all 42 ranks, including ties. Tree mode only
        # checks whether we have already seen this exact formula.
        if selection == "order":
            try:
                order = priority_order(expr)
            except (ArithmeticError, InvalidPriority):
                continue
            if order in orders:
                continue
            orders.add(order)
        chosen.append((rank, expr, score))
        if len(chosen) == 4:
            if parent_history is not None:
                parent_history.append({"top_four": eligible[:4], "selected": chosen})
            # Each record holds (rank, formula, score). Only the formula is inherited.
            return [parent for _, parent, _ in chosen]
    raise ValueError("Four distinct eligible expressions are required")


def _offspring(operator, *args):
    # *args collects the inputs here and passes them on to the selected operator.
    # Retry the same slot so rejection cannot change reproduction quotas.
    for _ in range(100):
        child = operator(*args)
        if valid_candidate(child):
            return child
    raise RuntimeError("No valid offspring for this slot after 100 attempts")



def next_generation(scored, rng: Random, *, parent_history=None, selection="tree",
                  probes=(), similarity_threshold=0.90):
    """Carry four elites forward, then generate 57 mutations, 24 crosses and 15 random trees.

    Reuse the same seeded Random across generations. The caller evaluates
    the returned population, including runtime checks for invalid math.
    """
    parents = select_elites(scored, parent_history=parent_history, selection=selection,
                            probes=probes, similarity_threshold=similarity_threshold)
    population = parents.copy()
    # Append to a separate list so the parent loop always visits exactly four entries.
    # Each parent gets 14 mutations. Randomly assign the remaining slot.
    extra = rng.randrange(4)
    for index, parent in enumerate(parents):
        # Exactly one parent gets the extra turn because True adds 1, False adds 0.
        for _ in range(14 + (index == extra)):
            population.append(_offspring(mutate, parent, rng))


    # Four parents give six pairs. Two passes in both directions produce
    # 6 × 2 × 2 = 24 children. Reversing the parents changes which tree gets edited.
    for first, second in combinations(parents, 2):
        for _ in range(2):
            population.append(_offspring(crossover, first, second, rng))
            population.append(_offspring(crossover, second, first, rng))
    # Independent draws from the initializer, without any parent material.
    # The last 15 slots start from scratch. Total = 4 + 57 + 24 + 15.
    for _ in range(15):
        population.append(_offspring(_random_tree, rng, 8))
    return population


def evolve(*, seed, grid_size, cost_range, bytecode_budget, weights,
           generations, maps_per_density=1, memory_score=None,
           patience=10, min_delta=0, history=None, mode="compiled",
           seed_baselines=True, density=None, parent_history=None,
           selection="tree", excess_penalty=2.0, similarity_threshold=0.90):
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

    # With five densities and two maps per density, one batch has ten maps.
    # Each entry pairs the grid with its independently computed optimal cost.
    def batch():
        return tuple(
            generate_map(seed=map_rng.getrandbits(128), size=grid_size,
                         cost_range=cost_range, density=density)
            for density in densities
            for _ in range(maps_per_density)
        )

    # Wrap the settings shared by all candidates so only the formula and maps vary.
    def score(expr, maps):
        return score_candidate(expr, maps, bytecode_budget=bytecode_budget,
                               weights=weights, memory_score=memory_score, mode=mode,
                               excess_penalty=excess_penalty)

    population = initialize_population(seed=seed, seed_baselines=seed_baselines)
    # The incumbent is the formula to beat. stale counts consecutive rounds
    # without enough improvement to replace it.
    incumbent = None
    stale = 0
    # Draw these once. Every generation sees them, so they count as training data.
    fixed = batch()
    # Flatten the snapshots from every training grid into one sequence.
    # The underscore ignores the optimal cost stored beside each grid.
    def sample(batch):
        return tuple(options for grid, _ in batch for options in frontiers(grid))

    if selection == "behavior":
        if not 0 < similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be in (0, 1]")
        fixed_probes = sample(fixed)
    for generation in range(generations):
        # Draw once per generation so every competitor faces the same new maps.
        fresh = batch()
        scored = []
        for expr in population:
            reference = score(expr, fixed)
            # Invalid arithmetic rules the formula out. Timeouts still get scored.
            if reference is None:
                continue
            randomized = score(expr, fresh)
            if randomized is None:
                continue
            # Example: 80 on fixed maps and 60 on fresh maps gives 75 overall.
            fitness = 0.75 * reference + 0.25 * randomized
            scored.append((expr, fitness))

        if not scored:
            raise ValueError("No valid candidates in this generation")
        if selection == "behavior":
            # max() returns the first tied winner. Putting smaller trees first
            # lets the simpler formula win an exact tie in behavior mode.
            scored.sort(key=lambda pair: tree_size(pair[0]))
        # Here we maximize fitness across formulas. Inside a search, training.py
        # minimizes priority across cells. These numbers answer different questions.
        winner, best = max(scored, key=lambda pair: pair[1])
        if patience is not None:
            # Compare on identical maps. A new batch can change both scores.
            # Look up this round’s score for the incumbent. Comparing with last
            # round’s score would mix in the effect of different maps.
            current = dict(scored).get(incumbent)
            # A parent can be filtered out by diversity selection. Recheck that
            # incumbent separately if it was absent from this generation.
            if current is None and incumbent is not None and incumbent not in population:
                a, b = score(incumbent, fixed), score(incumbent, fresh)
                if a is not None and b is not None:
                    current = 0.75 * a + 0.25 * b
            # A challenger must clear min_delta. For example, a gain of exactly 2
            # does not reset patience when min_delta is 2.
            if current is None or best - current > min_delta:
                incumbent, stale = winner, 0
            else:
                # A smaller formula can replace an equally fit one below, but an equal
                # score still counts as a round without improvement.
                stale += 1
                if selection == "behavior" and best == current and tree_size(winner) < tree_size(incumbent):
                    incumbent = winner
                winner, best = incumbent, current
        if history is not None:
            # Python counts from zero. Report generation numbers starting at one.
            history.append((generation + 1, winner, best, stale))
        # Stop before reproducing. This is why 11 scored rounds can produce
        # only 10 parent-history entries.
        if generation + 1 == generations or stale == patience:
            return winner, best
        probes = fixed_probes + sample(fresh) if selection == "behavior" else ()
        population = next_generation(
            scored, rng, parent_history=parent_history, selection=selection,
            probes=probes, similarity_threshold=similarity_threshold)
