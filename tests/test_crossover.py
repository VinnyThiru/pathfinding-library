import unittest
from random import Random

from pathfinding_library.crossover import crossover
from pathfinding_library.expressions import evaluate


class CrossoverTests(unittest.TestCase):
    def test_both_parents_and_depth(self):
        first = ("+", "g", 2)
        second = ("*", "h", 5)
        expected = {("+", "h", 2), ("+", 5, 2),
                    ("+", "g", "h"), ("+", "g", 5)}
        rng = Random(42)
        children = {crossover(first, second, rng, 1) for _ in range(100)}
        self.assertEqual(children, expected)

    def test_whole_subtree_and_seed(self):
        first = ("+", "g", ("*", 2, "h"))
        donor = ("/", "h", ("+", "g", 1))
        expected = ("+", "g", ("*", 2, donor))

        def sequence():
            rng = Random(42)
            return [crossover(first, donor, rng, 4) for _ in range(200)]

        children = sequence()
        self.assertEqual(children, sequence())
        self.assertIn(expected, children)
        self.assertEqual(evaluate(expected, {"g": 3, "h": 8}), 7)

    def test_reverse_and_fallback(self):
        self.assertEqual(crossover("g", ("+", "h", "h"), Random(0))[0], "+")
        self.assertEqual(crossover("g", "h", Random(0), 0), "g")

    def test_invalid_depth(self):
        for limit in (-1, True, 1.5, 0):
            with self.assertRaises(ValueError):
                crossover("g", ("+", "g", "h"), Random(0), limit)
