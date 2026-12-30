import unittest
from collections import Counter
from itertools import permutations
from random import Random
from unittest.mock import patch

from pathfinding_library.evolution import next_generation, select_elites
from pathfinding_library.population import BASELINES, valid_candidate


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.scored = list(zip(BASELINES, [4, 3, 2, 1])) + [(5, 0)]

    def test_rank_and_disqualification(self):
        scores = [(1, None), (2, 0), (3, 7), (4, 7), (5, 1), (6, float("nan"))]
        self.assertEqual(select_elites(scores), [3, 4, 5, 2])
        with self.assertRaises(ValueError):
            select_elites(scores[:4])

    @patch("pathfinding_library.evolution.crossover", return_value="h")
    @patch("pathfinding_library.evolution.mutate", return_value="g")
    @patch("pathfinding_library.evolution._random_tree", return_value=0.5)
    def test_equal_participation(self, immigrant, mutation, cross):
        pop = next_generation(self.scored, Random(42))
        self.assertEqual(pop, list(BASELINES) + ["g"] * 57 + ["h"] * 24 + [0.5] * 15)
        self.assertEqual(immigrant.call_count, 15)
        counts = Counter(c.args[0] for c in mutation.call_args_list)
        self.assertEqual(sorted(counts.values()), [14, 14, 14, 15])
        self.assertEqual(Counter(c.args[:2] for c in cross.call_args_list),
                         {pair: 2 for pair in permutations(BASELINES, 2)})

    def test_seeded_generation(self):
        pop = next_generation(self.scored, Random(42))
        self.assertEqual(len(pop), 100)
        self.assertEqual(pop[:4], list(BASELINES))
        self.assertEqual(pop, next_generation(self.scored, Random(42)))
        self.assertTrue(all(map(valid_candidate, pop)))

    @patch("pathfinding_library.evolution.mutate", side_effect=[("/", 1, 0)] + ["g"] * 57)
    def test_retry_same_slot(self, mutation):
        pop = next_generation(self.scored, Random(42))
        self.assertEqual(len(pop), 100)
        self.assertEqual(mutation.call_count, 58)
        self.assertEqual(mutation.call_args_list[0], mutation.call_args_list[1])

    @patch("pathfinding_library.evolution.crossover", return_value=("/", 1, 0))
    def test_impossible_cross_stops(self, cross):
        with self.assertRaises(RuntimeError):
            next_generation(self.scored, Random(42))

    def test_skip_repeated_parents_in_rank_order(self):
        scores = [("h", 9), ("h", 10), ("h", 9), ("h", 9),
                  (1, None), ("g", 5), (("+", "g", "h"), 5),
                  (("+", "g", "h"), 4), (2, 0)]
        trace = []
        pop = next_generation(scores, Random(3), parent_history=trace)
        self.assertEqual(pop[:4], ["h", "g", ("+", "g", "h"), 2])
        self.assertEqual(len(pop), 100)
        self.assertEqual([r[0] for r in trace[0]["selected"]], [1, 5, 6, 8])
        self.assertEqual([e for e, _ in trace[0]["top_four"]], ["h"]*4)

    def test_too_few_distinct_valid_parents(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            select_elites([("h", 1)] * 100 + [("g", 0), (2, 1), (3, None)])

    def test_order_skips_rescaled_and_squared_h(self):
        scored = [(e, 100-i) for i,e in enumerate([
            "h", ("*", 2, "h"), ("*", "h", "h"), ("/", 1, ("-", "g", 5)),
            "g", ("+", "g", "h"), ("+", "g", ("*", 2, "h"))])]
        self.assertEqual(select_elites(scored, selection="order"),
                         ["h", *BASELINES[:3]])
        with self.assertRaisesRegex(ValueError, "distinct"):
            select_elites(scored[:5], selection="order")

    @patch("pathfinding_library.evolution._random_tree",
           side_effect=[("/", 1, 0)] + [0.5] * 15)
    def test_retry_invalid_immigrant(self, immigrant):
        pop = next_generation(self.scored, Random(9))
        self.assertEqual(len(pop), 100)
        self.assertEqual(pop[-15:], [0.5] * 15)
        self.assertEqual(immigrant.call_count, 16)
