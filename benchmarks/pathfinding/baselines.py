"""Keep queue rules and expression evaluation identical across solvers."""
from pathfinding_library.population import BASELINES

# zip pairs each label with the formula at the same position in BASELINES.
SOLVERS = dict(zip(("Dijkstra", "A*", "Weighted A* (2)", "Greedy"), BASELINES))
