import unittest
from random import Random

from pathfinding_library.expressions import evaluate
from pathfinding_library.mutation import mutate


def depth(tree):
    if isinstance(tree, tuple):
        return 1 + max(depth(tree[1]), depth(tree[2]))
    return 0


class MutationTests(unittest.TestCase):
    def test_repeatable(self):
        def sequence():
            rng = Random(42)
            return [mutate(("+", "g", "h"), rng) for _ in range(50)]
        self.assertEqual(sequence(), sequence())
        self.assertGreater(len(set(sequence())), 1)

    def test_generations(self):
        rng = Random(17)
        parent = ("+", "g", "h")
        for _ in range(1000):
            child = mutate(parent, rng, 4)
            self.assertNotEqual(child, parent)
            self.assertLessEqual(depth(child), 4)
            try:
                evaluate(child, {"g": 0, "h": 3})
            except ZeroDivisionError:
                continue  # Discard the candidate, keep the parent.
            parent = child

    def test_single_leaf(self):
        child = mutate("g", Random(11), 0)
        self.assertNotEqual(child, "g")
        self.assertEqual(depth(child), 0)

    def test_invalid_limit(self):
        for limit in (-1, 0, True, 2.5):
            with self.assertRaises(ValueError):
                mutate(("+", "g", "h"), Random(1), limit)

    def test_small_terminals(self):
        from pathfinding_library.population import _random_tree
        rng = Random(1)
        for sample in ([mutate("h", rng, 0) for _ in range(100)],
                       [_random_tree(rng, 0) for _ in range(100)]):
            self.assertIn(0.5, sample)
            self.assertIn(1, sample)
