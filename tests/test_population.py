import sys
import unittest

from pathfinding_library.budget import run_trial
from pathfinding_library.fitness import METRICS
from pathfinding_library.population import (
    BASELINES, initialize_population, score_candidate, valid_candidate,
)
from pathfinding_library.training import TrainingMap


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.grid = TrainingMap(((1, 10, 1), (1, 1, 1)), (0, 0), (0, 2), (1, 10))
        self.weights = dict.fromkeys(METRICS, 0)
        self.weights["optimality"] = 1

    def score(self, expression, budget=100000):
        return score_candidate(expression, [(self.grid, 4)],
                               bytecode_budget=budget, weights=self.weights)

    def test_population(self):
        pop = initialize_population(seed=42)
        self.assertEqual(len(pop), 100)
        self.assertEqual(tuple(pop[:4]), BASELINES)
        self.assertEqual(pop, initialize_population(seed=42))
        self.assertNotEqual(pop, initialize_population(seed=43))
        self.assertTrue(all(map(valid_candidate, pop)))
        self.assertTrue(valid_candidate(-3.75))

    def test_rejection(self):
        for bad in [("/", 1, 0), float("nan"), ("/", 1, float("inf")),
                    "unknown", ("?", 1, 2)]:
            self.assertIsNone(self.score(bad))
        late = ("/", 1, ("-", "h", 2))
        self.assertTrue(valid_candidate(late))
        self.assertIsNone(self.score(late))
        self.assertIsNone(sys.gettrace())

    def test_boundary(self):
        used = run_trial(self.grid, "g", 100000).bytecodes
        self.assertEqual(self.score("g", used), 100)
        self.assertEqual(self.score("g", used - 1), 0)
        for limit in (0, 1, used - 1):
            trial = run_trial(self.grid, "g", limit)
            self.assertTrue(trial.exhausted)
            self.assertEqual(trial.bytecodes, limit)
            self.assertIsNone(sys.gettrace())
        with self.assertRaises(ValueError):
            self.score("g", -1)

    def test_expression_work_counted(self):
        simple = run_trial(self.grid, "g", 100000)
        extra = run_trial(self.grid, ("+", "g", 0), 100000)
        self.assertGreater(extra.bytecodes, simple.bytecodes)

    def test_weighted_selection_pressure(self):
        self.assertEqual(self.score("g"), 100)
        self.assertEqual(self.score("h"), 0)
        legacy = score_candidate("h", [(self.grid, 4)], weights=self.weights,
                                 bytecode_budget=100000, excess_penalty=0)
        self.assertAlmostEqual(legacy, 400 / 11)

    def test_memory_requires_measurement(self):
        self.weights["memory_efficiency"] = 1
        with self.assertRaises(ValueError):
            self.score("g")
        self.assertEqual(score_candidate("g", [(self.grid, 4)],
                         bytecode_budget=100000, weights=self.weights,
                         memory_score=lambda grid, expr: 70), 170)
