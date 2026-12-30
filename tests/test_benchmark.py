import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from benchmarks.pathfinding.maps import cases
from benchmarks.pathfinding.runner import WEIGHTS, benchmark, run
from pathfinding_library.evolution import evolve


class BenchmarkTests(TestCase):
    def test_patience(self):
        config = dict(seed=2, grid_size=4, cost_range=(1, 1), bytecode_budget=100,
                      weights=WEIGHTS, generations=10, patience=5)
        history = []
        with patch("pathfinding_library.evolution.score_candidate", return_value=0):
            evolve(**config, history=history)
        self.assertEqual([x[-1] for x in history], list(range(6)))

    def test_reset(self):
        history = []
        with patch("pathfinding_library.evolution.initialize_population", return_value=["g", "h"]), \
             patch("pathfinding_library.evolution.next_generation", return_value=["g", "h"]), \
             patch("pathfinding_library.evolution.score_candidate",
                   side_effect=[2,2,1,1, 2,2,3,3, 2,2,4,4, 2,2,4,4]):
            result = evolve(seed=1, grid_size=4, cost_range=(1, 1), bytecode_budget=500,
                            weights=WEIGHTS, generations=4, patience=2, min_delta=1,
                            history=history)
        self.assertEqual(result, ("h", 4))
        self.assertEqual([x[-1] for x in history], [0, 1, 0, 1])

    def test_maps_and_cap(self):
        maps = list(cases(4, 6, 5, (1, 5)))
        self.assertEqual(maps, list(cases(4, 6, 5, (1, 5))))
        rows = benchmark("g", maps, 10)
        self.assertEqual(len(rows), 25)
        self.assertTrue(all(r["exhausted"] and r["bytecodes"] == 10 for r in rows))
        with self.assertRaises(ValueError):
            benchmark(("/", 1, 0), maps, 5000)

    def test_export(self):
        with TemporaryDirectory() as folder:
            run(folder, count=2, size=3, generations=1)
            with (Path(folder) / "trials.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 10)
            self.assertEqual(len(set(r["map_seed"] for r in rows)), 2)
            self.assertEqual(json.loads((Path(folder) / "run.json").read_text())["count"], 2)

    def test_parent_log_and_weights(self):
        with TemporaryDirectory() as folder:
            for profile, expected in [("original", 5), ("consistency", 20)]:
                run(folder, count=1, size=3, generations=2, profile=profile)
                record = json.loads((Path(folder) / "run.json").read_text())
                self.assertEqual(record["config"]["weights"]["consistency"], expected)
                self.assertEqual(len(record["parent_history"]), 1)
                selected = record["parent_history"][0]["selected"]
                self.assertEqual(len({repr(expr) for _, expr, _ in selected}), 4)
