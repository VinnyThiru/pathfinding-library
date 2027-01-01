import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmarks.pathfinding.runner import run
from pathfinding_library.behavior import agreement, frontiers, similarity, tree_size
from pathfinding_library.evolution import select_elites
from pathfinding_library.training import generate_map


class BehaviorTests(TestCase):
    probes = [((1, 4), (10, 1)), ((1, 3), (2, 4))]

    def test_greedy_lookalikes_and_ties(self):
        grid, _ = generate_map(seed=42, size=12, cost_range=(1, 10))
        examples = frontiers(grid)
        self.assertTrue(examples)
        for expr in [("*", 2, "h"), ("*", "h", "h"), ("+", 0, "h")]:
            self.assertEqual(similarity(expr, "h", examples), 1)
        self.assertEqual(similarity("h", "g", self.probes), .5)
        self.assertEqual(similarity("h", "g", [((1, 1), (2, 1))]), 1)
        self.assertEqual(tree_size(("+", 1, ("*", 3, "h"))), 5)

    def test_threshold_inclusive(self):
        probes = [self.probes[1]] * 9 + self.probes[:1]
        scored = [("h", 10), ("g", 9), (("-", 0, "h"), 8), (2, 7)]
        log = []
        selected = select_elites(scored, selection="behavior", probes=probes,
                                 parent_history=log)
        self.assertEqual(log[0]["skipped"][0], (2, 1, .90))
        self.assertIn(2, log[0]["backfilled_ranks"])
        self.assertEqual(len(set(selected)), 4)
        self.assertEqual(select_elites(scored, selection="behavior", probes=probes,
                                       similarity_threshold=.91)[:2], ["h", "g"])

    def test_smaller_tree_on_equal_fitness(self):
        big = ("*", 2, "h")
        scored = [(big, 10), ("h", 10), ("g", 8), (("-", 0, "h"), 7),
                  (("-", 0, "g"), 6)]
        selected = select_elites(scored, selection="behavior", probes=self.probes)
        self.assertEqual(selected[0], "h")
        self.assertNotIn(big, selected)
        scored[0] = (big, 11)
        self.assertEqual(select_elites(scored, selection="behavior",
                                       probes=self.probes)[0], big)

    def test_no_decisions_and_invalid_threshold(self):
        with self.assertRaises(ValueError):
            agreement([], [])
        with self.assertRaises(ValueError):
            select_elites([], selection="behavior", similarity_threshold=1.1)
        four = [("h", 10), ("g", 9), (1, 8), (2, 7)]
        self.assertEqual(select_elites(four, selection="behavior", probes=[]),
                         ["h", "g", 1, 2])

    def test_run_records_training_probes(self):
        with TemporaryDirectory() as folder:
            run(folder, seed=42, count=2, size=6, generations=2,
                selection="behavior", density=.2)
            report = json.loads((Path(folder) / "run.json").read_text())
            self.assertEqual(report["config"]["similarity_threshold"], .90)
            trace = report["parent_history"][0]
            self.assertGreater(trace["probe_count"], 0)
            self.assertEqual(len(trace["selected"]), 4)
            self.assertTrue(trace["skipped"])
