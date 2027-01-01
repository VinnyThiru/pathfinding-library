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
            # Four-way moves make Manhattan distance a lower bound on remaining steps.
            # Multiplying by the cheapest possible step cost puts h in the same units as g.
            distance = abs(node[0] - self.goal[0]) + abs(node[1] - self.goal[1])
            score = score_fn(g, distance * self.cost_range[0])
            if not isfinite(score):
                raise ValueError("Nonfinite priority")
            return score

        # best holds the cheapest known arrival cost at each cell. The start is free.
        best = {self.start: 0}
        # Heap entries sort by (formula score, cost so far, coordinates).
        # Ties favor lower g, then smaller row and column. This also applies to Greedy.
        queue = [(priority(self.start, 0), 0, self.start)]
        while queue:
            # The heap already chose the lowest priority, so we can discard its value.
            _, g, node = heappop(queue)
            # A cheaper arrival may have been queued since this entry was added.
            # Leave old entries in the heap and ignore them when they come out.
            if g != best[node]:
                continue
            # Stop when the goal comes off the queue. With an evolved priority this
            # route can cost more than the optimum, which is why we measure quality.
            if node == self.goal:
                return g
            r, c = node
            # Try up, down, left and right. Diagonal moves are excluded.
            for row, col in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
                if not (0 <= row < len(self.costs) and 0 <= col < len(self.costs[row])):
                    continue
                cost = self.costs[row][col]
                neighbor = (row, col)
                # None marks a wall. An unseen cell defaults to infinity, so its first
                # finite route passes this check. Revisit a known cell only at lower cost.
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
    # size=80 means 80 rows by 80 columns. A tuple can describe a rectangle.
    shape = (size, size) if type(size) is int else size
    if (type(seed) is not int or not isinstance(shape, tuple) or len(shape) != 2
            or any(type(n) is not int or n < 1 for n in shape)):
        raise ValueError("Use an integer seed and positive integer dimensions")
    height, width = shape
    cells = height * width
    if not 0 <= density < 1 or round(cells * density) > cells - 2:
        raise ValueError("Density must leave room for two endpoints")

    layout = Random(seed)
    # Separate the terrain draws from the layout draws so paired experiments
    # can change tile costs while keeping the same walls and endpoints.
    terrain = Random(layout.getrandbits(128))
    # An 80 × 80 grid at 40% density has 6,400 × 0.40 = 2,560 walls.
    count = round(cells * density)
    for _ in range(100):
        # Sampling without replacement keeps both endpoints distinct and clear.
        # The starred variable collects all remaining sampled cells as walls.
        start, goal, *blocked = layout.sample(range(cells), count + 2)
        walls = set(blocked)
        costs = tuple(tuple(
            None if row * width + col in walls else terrain.randint(*cost_range)
            for col in range(width)) for row in range(height))
        # divmod converts a flat cell index into (row, column).
        grid = TrainingMap(costs, divmod(start, width), divmod(goal, width), cost_range)
        # The default priority is g, so this is Dijkstra with no search cap.
        # Reject disconnected maps. A valid map can still exceed a tested budget.
        optimal = grid.path_cost()
        if optimal is not None:
            return grid, optimal
    raise RuntimeError("No solvable map in 100 attempts. Try a lower density.")
