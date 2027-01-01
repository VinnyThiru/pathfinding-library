"""Use a separate seed stream from training."""
from random import Random

from pathfinding_library.training import generate_map


def cases(seed, size, count, cost_range, density=None):
    if type(count) is not int or count < 1:
        raise ValueError("Use a positive map count")
    # Keep test maps separate from the fixed and fresh training batches.
    rng = Random(f"held-out:{seed}")
    for i in range(count):
        # Without a fixed density, i % 5 cycles through five obstacle levels.
        level = (5, 10, 15, 20, 25)[i % 5] / 100 if density is None else density
        # Record this map seed so a single failure can be recreated later.
        key = rng.getrandbits(128)
        grid, optimal = generate_map(seed=key, size=size, density=level,
                                     cost_range=cost_range)
        yield i, key, level, grid, optimal
