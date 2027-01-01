import unittest

from pathfinding_library.fitness import (
    METRICS, pathfinding_fitness, pathfinding_scores, theoretical_fitness,
)


class PathfindingFitnessTests(unittest.TestCase):
    def setUp(self):
        self.weights = dict.fromkeys(METRICS, 10)
        self.good = dict(optimality=100, bytecode_efficiency=80,
                         memory_efficiency=60)

    def test_all_six(self):
        trials = [self.good, dict(self.good, optimality=60)]
        self.assertEqual(pathfinding_scores(trials), dict(
            optimality=80, bytecode_efficiency=80, memory_efficiency=60,
            success_rate=100, consistency=60, worst_case=60))
        self.assertEqual(pathfinding_fitness(self.weights, trials), 4400)

    def test_timeout(self):
        self.assertEqual(pathfinding_fitness(self.weights, [None]), 0)
        self.assertEqual(pathfinding_scores([self.good, None]), dict(
            optimality=50, bytecode_efficiency=40, memory_efficiency=30,
            success_rate=50, consistency=50, worst_case=0))

    def test_disabled_metrics(self):
        weights = dict.fromkeys(METRICS, 0)
        weights["success_rate"] = 100
        self.assertEqual(pathfinding_fitness(weights, [self.good]), 10000)
        self.assertEqual(theoretical_fitness(weights), 10000)

    def test_invalid_inputs(self):
        for weights in (dict.fromkeys(METRICS, 0), {"typo": 3},
                        dict(self.weights, consistency=2.5)):
            with self.assertRaises(ValueError):
                pathfinding_fitness(weights, [self.good])
        for trials in ([], [{}], [dict(self.good, optimality=float("nan"))]):
            with self.assertRaises(ValueError):
                pathfinding_scores(trials)

    def test_excess_cost_penalty(self):
        for ratio, expected in [(1, 100), (1.1, 80), (1.25, 50), (1.5, 0), (2, 0)]:
            trials = [dict(self.good, optimality=100 / ratio)]
            before = pathfinding_scores(trials)
            after = pathfinding_scores(trials, excess_penalty=2)
            self.assertAlmostEqual(after.pop("optimality"), expected)
            before.pop("optimality")
            self.assertEqual(before, after)
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                pathfinding_scores([None], excess_penalty=bad)
