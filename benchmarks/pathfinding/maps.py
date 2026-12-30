"""Use a separate seed stream from training."""
from random import Random

from pathfinding_library.training import generate_map


def cases(seed, size, count, cost_range):
    if type(count) is not int or count < 1:
        raise ValueError("Use a positive map count")
    rng = Random(f"held-out:{seed}")
    for i in range(count):
        density = (5, 10, 15, 20, 25)[i % 5] / 100
        key = rng.getrandbits(128)
        grid, optimal = generate_map(seed=key, size=size, density=density,
                                     cost_range=cost_range)
        yield i, key, density, grid, optimal
