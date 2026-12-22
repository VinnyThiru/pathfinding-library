"""Tests for mathematical expression trees."""

import unittest

from pathfinding_library.expressions import evaluate


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.variables = {"g": 3, "h": 5}

    def test_constant(self):
        self.assertEqual(evaluate(2, self.variables), 2)

    def test_variable(self):
        self.assertEqual(evaluate("g", self.variables), 3)

    def test_baselines(self):
        for expression, expected in [
            ("g", 3),
            ("h", 5),
            (("+", "g", "h"), 8),
            (("+", "g", ("*", 2, "h")), 13),
        ]:
            with self.subTest(expression=expression):
                self.assertEqual(evaluate(expression, self.variables), expected)

    def test_nested_subtraction_and_division(self):
        self.assertEqual(
            evaluate(("/", ("-", "h", "g"), 2), self.variables), 1
        )

    def test_unknown_variable(self):
        with self.assertRaises(KeyError):
            evaluate("x", self.variables)

    def test_unknown_operator(self):
        with self.assertRaises(ValueError):
            evaluate(("?", 1, 2), self.variables)

    def test_invalid_tree(self):
        for expression in [("+", 1), ["+", 1, 2], True]:
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    evaluate(expression, self.variables)

    def test_non_numeric_variable(self):
        with self.assertRaises(TypeError):
            evaluate("g", {"g": "three"})

    def test_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            evaluate(("/", "g", 0), self.variables)


if __name__ == "__main__":
    unittest.main()
