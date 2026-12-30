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

The runner allows up to 30 generations with patience=10. After ten rounds without a challenger beating
the incumbent by more than min_delta (default zero raw fitness points),
training stops. Both compete on the same fixed and fresh batches each round.
Set patience=None in evolve for fixed generations. Pass history=[] to
collect (round, expression, fitness, consecutive rounds without improvement).
Memory scoring is disabled in this benchmark.

## Comparing execution modes

Trees still drive mutation and crossover. The compiled evaluator converts a
validated tree into a cached Python callable before the opcode counter starts.
Only g, h, finite numeric literals and the four arithmetic operators are allowed.
Each arithmetic result is checked for finiteness. The interpreted evaluator
uses the recursive tree walker through the same search interface. Both count
search work only, excluding preparation. This interface changes opcode counts
relative to older versions. Rerun both modes on the same revision.

The benchmark defaults to 100 random candidates. Add --seed-baselines to
insert the four reference formulas. Random generation can still produce any
baseline, including h. Direct library calls retain seed_baselines=True for
compatibility. Baselines are always included in the comparison.

Run the same weighted test in both modes:

```sh
for mode in interpreted compiled; do
  python -m benchmarks.pathfinding.runner --mode "$mode" --out "benchmark-results/$mode" \
    --size 80 --density 0.40 --max-cost 10 --maps-per-density 5 \
    --budget 100000 --seed 42 --count 100 --patience 10 --generations 30
done
```

The density option applies to both training and evaluation. With one density
and five maps per density each generation uses five fixed and five fresh maps.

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

## Parent diversity and fitness profiles

At each reproduction step, scan valid candidates in descending fitness order.
Ties retain population order. The default selection skips duplicate expression
trees and keeps the next best distinct candidate. If fewer than four qualify,
selection raises an error. The reproduction quotas remain 4 elites, 72 mutations
and 24 crossover children.

With `--selection order`, also skip candidates producing the same priority
ordering (including ties) on a fixed 6 by 7 grid of test inputs. Formulas
undefined on those probes cannot be parents in this mode. This approximates
behavior, so formulas may agree here and differ elsewhere.

The benchmark default `--profile consistency` assigns 20 to consistency and 5
to bytecode efficiency. Use `--profile original` to swap those two weights back.
Both keep success at 40, optimality at 30, worst case at 5 and memory at 0.
For each reproduction, run.json records the unfiltered top four eligible pairs
and the selected (eligible rank, tree, raw fitness) triples in parent_history.
The final scored generation has no reproduction step.
