"""Tests for developer-weighted linear fitness scoring."""

import unittest

from pathfinding_library.fitness import (
    actual_fitness,
    theoretical_fitness,
    fitness_gap,
)


class FitnessTests(unittest.TestCase):
    def test_agreed_formulas(self):
        weights = {"accuracy": 90, "speed": 50}
        scores = {"accuracy": 80, "speed": 60}
        self.assertEqual(actual_fitness(weights, scores), 10200)
        self.assertEqual(theoretical_fitness(weights), 14000)
        self.assertEqual(fitness_gap(weights, scores), 3800)

    def test_perfect_score(self):
        weights = {"accuracy": 100, "speed": 1}
        scores = {"accuracy": 100, "speed": 100}
        self.assertEqual(fitness_gap(weights, scores), 0)

    def test_priorities_can_reverse_rankings(self):
        a = {"accuracy": 90, "memory": 20}
        b = {"accuracy": 80, "memory": 90}
        accuracy_first = {"accuracy": 100, "memory": 1}
        memory_first = {"accuracy": 1, "memory": 100}
        self.assertGreater(actual_fitness(accuracy_first, a), actual_fitness(accuracy_first, b))
        self.assertLess(actual_fitness(memory_first, a), actual_fitness(memory_first, b))

    def test_metric_order_does_not_matter(self):
        self.assertEqual(actual_fitness({"a": 10, "b": 20}, {"b": 30, "a": 40}), 1000)

    def test_mismatched_metrics(self):
        with self.assertRaises(ValueError):
            actual_fitness({"accuracy": 50}, {"speed": 50})

    def test_invalid_weights(self):
        for value in [0, 101, float("nan"), float("inf"), True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    theoretical_fitness({"accuracy": value})

    def test_invalid_scores(self):
        for value in [-1, 101, float("nan"), float("inf"), True]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    actual_fitness({"accuracy": 50}, {"accuracy": value})

    def test_empty_weights(self):
        with self.assertRaises(ValueError):
            theoretical_fitness({})


if __name__ == "__main__":
    unittest.main()
