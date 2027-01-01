import unittest
from unittest.mock import patch

from benchmarks.pathfinding.maps import cases
from benchmarks.pathfinding.runner import WEIGHTS
from pathfinding_library.budget import run_trial
from pathfinding_library.compiler import prepare
from pathfinding_library.evolution import evolve
from pathfinding_library.expressions import InvalidPriority
from pathfinding_library.population import BASELINES, initialize_population


class CompilerTests(unittest.TestCase):
    def test_tree_equivalence(self):
        trees = initialize_population(seed=42, seed_baselines=False)
        self.assertEqual(len(trees), 100)
        self.assertNotEqual(tuple(trees[:4]), BASELINES)
        for tree in trees:
            direct, reference = prepare(tree), prepare(tree, "interpreted")
            for g, h in [(0, 17), (41, 6), (82, 0)]:
                try:
                    expected = reference(g, h)
                except ArithmeticError as error:
                    with self.assertRaises(type(error)):
                        direct(g, h)
                else:
                    self.assertEqual(direct(g, h), expected)
                    self.assertIs(type(direct(g, h)), type(expected))

    def test_cache_and_invalid_inputs(self):
        self.assertIs(prepare(BASELINES[2]), prepare(BASELINES[2]))
        self.assertIs(type(prepare(1)(0, 0)), int)
        self.assertIs(type(prepare(1.0)(0, 0)), float)
        for bad in (True, "x", ("**", "g", 2), ("+", "g", True), float("inf")):
            with self.assertRaises(ValueError):
                prepare(bad)
        with self.assertRaises(InvalidPriority):
            prepare(("/", 1, ("*", 1e308, "g")))(10, 0)
        with self.assertRaises(ZeroDivisionError):
            prepare(("/", 1, "h"))(10, 0)

    def test_paired_search(self):
        for _, _, density, grid, _ in cases(42, 12, 5, (1, 10), .4):
            self.assertEqual(density, .4)
            for expr in BASELINES:
                fast = run_trial(grid, expr, 1000000)
                # The first search must count the same work as a repeat, even
                # before we test the exact budget and one instruction below it.
                self.assertEqual(run_trial(grid, expr, 1000000), fast)
                slow = run_trial(grid, expr, 1000000, mode="interpreted")
                self.assertIsNotNone(fast.cost)
                self.assertEqual(fast.cost, slow.cost)
                self.assertLess(fast.bytecodes, slow.bytecodes)
                self.assertTrue(run_trial(grid, expr, fast.bytecodes-1).exhausted)
                self.assertEqual(run_trial(grid, expr, fast.bytecodes), fast)

    def test_default_patience(self):
        history = []
        with patch("pathfinding_library.evolution.score_candidate", return_value=1):
            evolve(seed=42, grid_size=5, cost_range=(1, 5), bytecode_budget=1000,
                   weights=WEIGHTS, generations=30, history=history, seed_baselines=False)
        self.assertEqual([row[3] for row in history], list(range(11)))
