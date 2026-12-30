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
selection raises an error. Each subsequent generation contains 4 elites, 57 mutations,
24 crossover children and 15 fresh random trees. Every parent supplies 14
mutations, with one extra parent chosen uniformly for the 57th mutation.
Random trees use the same generator as the initial population. They may
repeat an existing formula. Both random generation and mutation explicitly
offer 0.5 and 1 as leaves.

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

## Excess path cost

Training and the benchmark now default to `--excess-penalty 2`. For a successful
trial with cost C and optimal cost C*, the optimality component is
`100 * max(0, 1 - penalty * (C/C* - 1))`. A 10% overrun earns 80 points and
a 50% overrun earns zero. The weighted sum and success credit stay unchanged.
Consistency and worst case still use the original inverse cost ratio.

Use `--excess-penalty 0` to restore the previous inverse-ratio score, or pass
`excess_penalty=0` to evolve or score_candidate. For direct calls to the
lower-level pathfinding_scores and pathfinding_fitness functions, pass raw
inverse-ratio percentages and specify excess_penalty=2 to apply the penalty.
These helpers default to consuming existing scores unchanged. The CSV always
reports raw measured costs and ratios.

## Behavioral similarity

The benchmark CLI defaults to `--selection behavior --similarity-threshold 0.95`.
For the Python API, pass `selection="behavior"` to evolve or run. The previous
tree and order modes remain available for comparison.

Each round replays a short Dijkstra search on the fixed and fresh training
grids. Each snapshot contains competing nodes sorted by cost so far, then
coordinates. For every candidate, record the index of the lowest-priority
node in each snapshot. The first index wins ties, as in the search queue.
Similarity is the fraction of snapshots with matching choices. The filter
uses at most 32 snapshots in the first 128 queue pops per grid. This work is
outside the per-search bytecode budget and never uses held-out maps.

During reproduction, scan candidates by fitness, then by smaller tree size.
Skip an expression if its choices match any chosen parent's at or above the
threshold. A formula that fails arithmetic on a probe is ineligible for that
round's parent selection. If fewer than four behaviors qualify, backfill
with the best skipped distinct trees to keep all four slots. With zero
snapshots, selection uses fitness, size and distinct trees alone. Fewer than
four eligible trees still raises an error.

In run.json, each parent history entry includes probe_count, skipped triples
(candidate rank, matched parent rank, agreement fraction) and backfilled_ranks.
The filter is a sample-based diversity heuristic. It cannot establish global
equivalence or simplify a single tree internally.

```python
from pathfinding_library.behavior import frontiers, similarity
from pathfinding_library.training import generate_map

grid, _ = generate_map(seed=42, size=80, density=.4, cost_range=(1, 10))
print(similarity("h", ("*", "h", "h"), frontiers(grid)))
```
