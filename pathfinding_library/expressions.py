"""Represent and evaluate mathematical expressions as immutable trees.

A tree is a number, a variable name, or a tuple (operator, left, right).
For example, ("+", "g", ("*", 2, "h")) represents g + 2*h.
"""

import operator
from typing import Mapping, Union


Number = Union[int, float]
Expression = Union[Number, str, tuple[str, "Expression", "Expression"]]

OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}


def evaluate(expression: Expression, variables: Mapping[str, Number]) -> Number:
    """Evaluate a tree using the supplied variable values.

    Unknown variables raise KeyError, invalid trees raise ValueError or
    TypeError, and division by zero raises ZeroDivisionError.
    """
    if isinstance(expression, (int, float)) and not isinstance(expression, bool):
        return expression

    if isinstance(expression, str):
        value = variables[expression]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"Variable {expression!r} must be numeric")
        return value

    if not isinstance(expression, tuple) or len(expression) != 3:
        raise ValueError("Expected a number, variable, or (operator, left, right)")

    op, left, right = expression
    if not isinstance(op, str) or op not in OPERATORS:
        raise ValueError(f"Unsupported operator: {op!r}")

    return OPERATORS[op](evaluate(left, variables), evaluate(right, variables))
