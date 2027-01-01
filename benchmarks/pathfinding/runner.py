"""Run from the repository root with python -m benchmarks.pathfinding.runner."""
import argparse
import csv
import json
import platform
from pathlib import Path

from pathfinding_library.budget import run_trial
from pathfinding_library.evolution import evolve
from pathfinding_library.expressions import InvalidPriority
from .baselines import SOLVERS
from .maps import cases

WEIGHTS = dict(optimality=30, bytecode_efficiency=20, success_rate=40,
               memory_efficiency=0, consistency=5, worst_case=5)
# Change only the two weights under study while retaining the original profile.
PROFILES = {"original": WEIGHTS,
            "consistency": dict(WEIGHTS, bytecode_efficiency=5, consistency=20)}


def benchmark(expression, maps, budget, *, mode="compiled"):
    # Expand the baseline dictionary and add the evolved winner under its own
    # label. If it equals h, its results should match Greedy.
    solvers = {**SOLVERS, "WCKD": expression}
    rows = []
    # Loop over maps first so every solver gets exactly the same test case.
    for index, key, density, grid, optimal in maps:
        for name, formula in solvers.items():
            try:
                trial = run_trial(grid, formula, budget, mode=mode)
            except (ArithmeticError, InvalidPriority) as exc:
                raise ValueError(f"{name} disqualified on map {index}") from exc
            # Keep failed trials too. Dropping them would inflate the success rate.
            rows.append(dict(map_id=index, map_seed=str(key), density=density,
                             solver=name, budget=budget, optimal=optimal,
                             cost=trial.cost, success=int(trial.cost is not None),
                             exhausted=int(trial.exhausted), bytecodes=trial.bytecodes,
                             # Here actual / optimal is 1 for a cheapest route and 1.2 for 20% excess.
                             # Fitness uses the inverse ratio internally. A failure has no cost ratio.
                             cost_ratio=trial.cost / optimal if trial.cost is not None else None))
    return rows


def run(out, seed=42, size=8, count=100, budget=30000, generations=30, max_cost=1,
        patience=10, mode="compiled", seed_baselines=False, density=None,
        maps_per_density=1, profile="consistency", selection="tree", excess_penalty=2.0,
        similarity_threshold=0.90):
    history, parents = [], []
    config = dict(seed=seed, grid_size=size, cost_range=(1, max_cost),
                  bytecode_budget=budget, weights=PROFILES[profile], generations=generations,
                  patience=patience, mode=mode, seed_baselines=seed_baselines,
                  density=density, maps_per_density=maps_per_density, selection=selection,
                  excess_penalty=excess_penalty, similarity_threshold=similarity_threshold)
    # First train using only the map batches inside evolve().
    winner, score = evolve(**config, history=history, parent_history=parents)
    # Now freeze the winner. These held-out results never select parents.
    rows = benchmark(winner, cases(seed, size, count, config["cost_range"], density), budget, mode=mode)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Save the settings and parent choices beside the CSV so we can explain
    # which candidates were deferred and reproduce the experiment.
    metadata = dict(profile=profile, parent_history=parents, config=config, count=count, history=history, winner=winner,
                    fitness=score, python=platform.python_version())
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Winner", winner, "after", len(history), "generations")
    for name in (*SOLVERS, "WCKD"):
        group = [r for r in rows if r["solver"] == name]
        # Average cost ratios only where a route exists. Different solvers may
        # finish different maps, so compare shared successes for a paired study.
        solved = [r["cost_ratio"] for r in group if r["success"]]
        ratio = sum(solved) / len(solved) if solved else None
        print(name, len(solved), "/", count, "mean opcodes",
              sum(r["bytecodes"] for r in group) / count, "solved ratio", ratio)


# Running this module from the terminal starts the experiment. Importing
# its functions in tests leaves the command-line parser inactive.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="benchmark-results")
    parser.add_argument("--selection", choices=("tree", "order", "behavior"), default="behavior")
    parser.add_argument("--similarity-threshold", type=float, default=0.90)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="consistency")
    parser.add_argument("--mode", choices=("compiled", "interpreted"), default="compiled")
    parser.add_argument("--seed-baselines", action="store_true")
    parser.add_argument("--excess-penalty", type=float, default=2.0)
    parser.add_argument("--density", type=float)
    for option, default in dict(seed=42, size=8, count=100, budget=30000,
                                generations=30, max_cost=1, patience=10, maps_per_density=1).items():
        parser.add_argument("--" + option.replace("_", "-"), type=int, default=default)
    run(**vars(parser.parse_args()))
