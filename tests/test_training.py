import unittest

from pathfinding_library.training import TrainingMap, generate_map


class TrainingTests(unittest.TestCase):
    def test_cheaper_detour(self):
        grid = TrainingMap(((1, 10, 1), (1, 1, 1)), (0, 0), (0, 2), (1, 10))
        self.assertEqual(grid.path_cost(), 4)
        self.assertEqual(grid.path_cost(("+", "g", "h")), 4)
        self.assertEqual(grid.path_cost("h"), 11)

    def test_paired_maps(self):
        plain, steps = generate_map(seed=42)
        fixed, cost = generate_map(seed=42, cost_range=(5, 5))
        weighted, optimum = generate_map(seed=42, cost_range=(1, 100))
        self.assertEqual((weighted, optimum), generate_map(seed=42, cost_range=(1, 100)))
        self.assertFalse(fixed.weighted)
        self.assertTrue(weighted.weighted)
        self.assertEqual(cost, 5 * steps)
        self.assertEqual(plain.start, weighted.start)
        self.assertEqual(plain.goal, weighted.goal)
        def walls(grid):
            return [v is None for row in grid.costs for v in row]
        self.assertEqual(walls(plain), walls(weighted))
        self.assertEqual(sum(walls(weighted)), 60)
        self.assertTrue(all(1 <= x <= 100 for row in weighted.costs
                            for x in row if x is not None))
        self.assertEqual(weighted.path_cost(("+", "g", "h")), optimum)

    def test_invalid_ranges(self):
        for bounds in [(0, 1), (5, 2), (True, 3), (1, 2.5), (1,), None]:
            with self.assertRaises(ValueError):
                generate_map(seed=42, cost_range=bounds)

    def test_walls_and_invalid_expression(self):
        grid = TrainingMap(((1, None, 1),), (0, 0), (0, 2), (1, 1))
        self.assertIsNone(grid.path_cost())
        with self.assertRaises(ZeroDivisionError):
            grid.path_cost(("/", "h", "g"))
