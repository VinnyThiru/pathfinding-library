# Pathfinding Library

An experimental Python library for evolving mathematical pathfinding priority functions using symbolic genetic programming, with an emphasis on computational budgets.

## Status

The evolutionary loop and paired grid benchmark run on CPython. Use the same
interpreter build for comparisons. Native work such as heap internals is excluded.

From the repository root, outside a debugger or coverage tool:

```sh
python -m unittest discover -s tests
python -m benchmarks.pathfinding.runner --seed 42 --count 500 --budget 30000
```

The runner writes benchmark-results/trials.csv and run.json (settings,
interpreter version, winner and history). Choose a different --out directory
to preserve an earlier run. Defaults use 8x8 unit-cost grids. Set --max-cost
to a positive integer for weighted terrain. Dijkstra supplies reference costs.
The ratio is actual cost divided by optimal cost, blank on failure.
All five entries use identical test maps from a separate random stream.
The winner may duplicate a baseline. Invalid arithmetic disqualifies the
winner and aborts the benchmark.

The runner sets patience=5. After five rounds without a challenger beating
the incumbent by more than min_delta (default zero raw fitness points),
training stops. Both compete on the same fixed and fresh batches each round.
Calling evolve directly defaults to fixed generations. Pass history=[] to
collect (round, expression, fitness, consecutive rounds without improvement).
Memory scoring is disabled in this benchmark.

## Workflow

1. Represent and evaluate mathematical expressions.
2. Evolve expressions via selection, mutation, and crossover.
3. Evaluate them against classical pathfinding baselines under controlled budgets.
4. Test generalization on held-out maps.

## Structure

- `pathfinding_library/`: reusable expression and evolutionary modules.
- `benchmarks/pathfinding/`: grid environments, baseline comparisons, and benchmark runner.
- `tests/`: automated tests for the library.
- `examples/`: usage examples as the library develops.
