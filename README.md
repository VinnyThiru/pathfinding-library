# Pathfinding Library

An experimental Python library for evolving mathematical pathfinding priority functions using symbolic genetic programming, with an emphasis on computational budgets.

## Status

Project scaffold only. Algorithms and benchmark results have not yet been implemented.

## Planned workflow

1. Represent and evaluate mathematical expressions.
2. Evolve expressions via selection, mutation, and crossover.
3. Evaluate them against classical pathfinding baselines under controlled budgets.
4. Test generalization on held-out maps.

## Structure

- `pathfinding_library/`: reusable expression and evolutionary modules.
- `benchmarks/pathfinding/`: grid environments, baseline comparisons, and benchmark runner.
- `tests/`: automated tests for the library.
- `examples/`: usage examples as the library develops.
