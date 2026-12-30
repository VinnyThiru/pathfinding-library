"""Keep queue rules and expression evaluation identical across solvers."""
from pathfinding_library.population import BASELINES

SOLVERS = dict(zip(("Dijkstra", "A*", "Weighted A* (2)", "Greedy"), BASELINES))
