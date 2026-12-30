"""Seeded four-way training grids. Entering a tile costs its value."""
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf, isfinite
from random import Random
from typing import Optional

from .expressions import Expression
from .compiler import prepare

Point = tuple[int, int]


@dataclass(frozen=True)
class TrainingMap:
    costs: tuple[tuple[Optional[int], ...], ...]  # None denotes a wall
    start: Point
    goal: Point
    cost_range: tuple[int, int]

    @property
    def weighted(self):
        return self.cost_range[0] != self.cost_range[1]

    def path_cost(self, expression: Expression = "g") -> Optional[int]:
        """Return the cost at first goal pop. Default priority g is Dijkstra.

        Use the same queue, tie breaks and movement rules for each candidate.
        Invalid expressions propagate errors for the caller to reject.
        """
        return self.search(prepare(expression))

    def search(self, score_fn) -> Optional[int]:
        """Use one prepared priority callable throughout the search."""
        def priority(node, g):
            distance = abs(node[0] - self.goal[0]) + abs(node[1] - self.goal[1])
            score = score_fn(g, distance * self.cost_range[0])
            if not isfinite(score):
                raise ValueError("Nonfinite priority")
            return score

        best = {self.start: 0}
        queue = [(priority(self.start, 0), 0, self.start)]
        while queue:
            _, g, node = heappop(queue)
            if g != best[node]:
                continue
            if node == self.goal:
                return g
            r, c = node
            for row, col in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
                if not (0 <= row < len(self.costs) and 0 <= col < len(self.costs[row])):
                    continue
                cost = self.costs[row][col]
                neighbor = (row, col)
                if cost is None or g + cost >= best.get(neighbor, inf):
                    continue
                best[neighbor] = g + cost
                heappush(queue, (priority(neighbor, g + cost), g + cost, neighbor))
        return None


def generate_map(*, seed: int, cost_range=(1, 1), size=20, density=0.15):
    """Return (solvable map, optimal cost). Bounds are inclusive positive ints.

    For paired comparisons, changing cost_range preserves walls and endpoints.
    Use size=N or size=(height, width). The start is free. Equal bounds give a constant cost per move.
    """
    if (not isinstance(cost_range, tuple) or len(cost_range) != 2
            or any(type(x) is not int or x < 1 for x in cost_range)
            or cost_range[0] > cost_range[1]):
        raise ValueError("Expected cost_range=(low, high) with 1 <= low <= high")
    shape = (size, size) if type(size) is int else size
    if (type(seed) is not int or not isinstance(shape, tuple) or len(shape) != 2
            or any(type(n) is not int or n < 1 for n in shape)):
        raise ValueError("Use an integer seed and positive integer dimensions")
    height, width = shape
    cells = height * width
    if not 0 <= density < 1 or round(cells * density) > cells - 2:
        raise ValueError("Density must leave room for two endpoints")

    layout = Random(seed)
    terrain = Random(layout.getrandbits(128))
    count = round(cells * density)
    for _ in range(100):
        start, goal, *blocked = layout.sample(range(cells), count + 2)
        walls = set(blocked)
        costs = tuple(tuple(
            None if row * width + col in walls else terrain.randint(*cost_range)
            for col in range(width)) for row in range(height))
        grid = TrainingMap(costs, divmod(start, width), divmod(goal, width), cost_range)
        optimal = grid.path_cost()
        if optimal is not None:
            return grid, optimal
    raise RuntimeError("No solvable map in 100 attempts. Try a lower density.")
