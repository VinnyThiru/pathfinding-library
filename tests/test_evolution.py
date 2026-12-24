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
    def test_equal_participation(self, mutation, cross):
        pop = next_generation(self.scored, Random(42))
        self.assertEqual(pop, list(BASELINES) + ["g"] * 72 + ["h"] * 24)
        self.assertEqual(Counter(c.args[0] for c in mutation.call_args_list),
                         {parent: 18 for parent in BASELINES})
        self.assertEqual(Counter(c.args[:2] for c in cross.call_args_list),
                         {pair: 2 for pair in permutations(BASELINES, 2)})

    def test_seeded_generation(self):
        pop = next_generation(self.scored, Random(42))
        self.assertEqual(len(pop), 100)
        self.assertEqual(pop[:4], list(BASELINES))
        self.assertEqual(pop, next_generation(self.scored, Random(42)))
        self.assertTrue(all(map(valid_candidate, pop)))

    @patch("pathfinding_library.evolution.mutate", side_effect=[("/", 1, 0)] + ["g"] * 72)
    def test_retry_same_slot(self, mutation):
        pop = next_generation(self.scored, Random(42))
        self.assertEqual(len(pop), 100)
        self.assertEqual(mutation.call_count, 73)
        self.assertEqual(mutation.call_args_list[0], mutation.call_args_list[1])

    @patch("pathfinding_library.evolution.crossover", return_value=("/", 1, 0))
    def test_impossible_cross_stops(self, cross):
        with self.assertRaises(RuntimeError):
            next_generation(self.scored, Random(42))
