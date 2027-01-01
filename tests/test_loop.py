import unittest
from unittest.mock import patch

from pathfinding_library.evolution import evolve
from pathfinding_library.fitness import METRICS
from pathfinding_library.training import generate_map


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(seed=42, grid_size=(4, 6), cost_range=(1, 10),
                           weights=dict(dict.fromkeys(METRICS, 1), memory_efficiency=0),
                           bytecode_budget=3000, generations=2)

    def test_rectangular(self):
        grid, optimal = generate_map(seed=8, size=(7, 13), cost_range=(2, 8))
        self.assertEqual(len(grid.costs), 7)
        self.assertTrue(all(len(row) == 13 for row in grid.costs))
        self.assertEqual(grid.path_cost(("+", "g", "h")), optimal)
        self.assertEqual(generate_map(seed=5, size=7), generate_map(seed=5, size=(7, 7)))

    def test_reproducible_run(self):
        self.assertEqual(evolve(**self.config), evolve(**self.config))

    @patch("pathfinding_library.evolution.initialize_population", return_value=["g", "h"])
    @patch("pathfinding_library.evolution.next_generation", return_value=["g", "h"])
    @patch("pathfinding_library.evolution.generate_map")
    @patch("pathfinding_library.evolution.score_candidate")
    def test_final_winner_and_batches(self, score, make_map, reproduce, initial):
        make_map.side_effect = range(15)
        # g wins round one with 100. h wins round two with only 85.
        score.side_effect = [100, 100, 80, 0, 100, 0, 80, 100]
        self.assertEqual(evolve(**self.config), ("h", 85))
        self.assertEqual(reproduce.call_args.args[0], [("g", 100), ("h", 60)])
        batches = [call.args[1] for call in score.call_args_list]
        fixed, fresh, newer = [tuple(range(i, i+5)) for i in (0, 5, 10)]
        self.assertEqual(batches, [fixed, fresh]*2 + [fixed, newer]*2)
        self.assertEqual([c.kwargs["density"] for c in make_map.call_args_list],
                         [0.05, 0.10, 0.15, 0.20, 0.25]*3)

    @patch("pathfinding_library.evolution.initialize_population", return_value=[1, 2, 3])
    @patch("pathfinding_library.evolution.score_candidate")
    def test_invalid_vs_zero(self, score, initial):
        self.config["generations"] = 1
        score.side_effect = [None, 100, None, 0, 0]
        self.assertEqual(evolve(**self.config), (3, 0))

    def test_invalid_counts(self):
        for field in ("generations", "maps_per_density"):
            with self.assertRaises(ValueError):
                evolve(**dict(self.config, **{field: 0}))
