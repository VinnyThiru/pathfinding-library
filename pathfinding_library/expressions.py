"""Represent and evaluate mathematical expressions as immutable trees.

A tree is a number, a variable name, or a tuple (operator, left, right).
For example, ("+", "g", ("*", 2, "h")) represents g + 2*h.
"""

import operator
from math import isfinite
from typing import Mapping, Union


Number = Union[int, float]
Expression = Union[Number, str, tuple[str, "Expression", "Expression"]]

# The table maps a symbol to a function. For example, looking up "+"
# gives operator.add, which adds the two evaluated branches.
OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}


class InvalidPriority(ValueError):
    pass


def _finite(value):
    if isinstance(value, float) and not isfinite(value):
        raise InvalidPriority("Nonfinite expression value")
    return value


def evaluate(expression: Expression, variables: Mapping[str, Number]) -> Number:
    """Evaluate a tree using the supplied variable values.

    Unknown variables raise KeyError, invalid trees raise ValueError or
    TypeError, and division by zero raises ZeroDivisionError.
    """
    # A number is a leaf. Stop recursing here. Python treats bool as a kind
    # of integer, so explicitly exclude True and False.
    if isinstance(expression, (int, float)) and not isinstance(expression, bool):
        return _finite(expression)

    if isinstance(expression, str):
        # Look up the variable for this particular cell. The same tree can
        # produce a different priority at every step of the search.
        value = variables[expression]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"Variable {expression!r} must be numeric")
        return _finite(value)

    if not isinstance(expression, tuple) or len(expression) != 3:
        raise ValueError("Expected a number, variable, or (operator, left, right)")

    # Unpack the tree into its operation and two smaller expressions.
    op, left, right = expression
    if not isinstance(op, str) or op not in OPERATORS:
        raise ValueError(f"Unsupported operator: {op!r}")

    # For g + 2*h with g=3 and h=4, the right branch returns 8. The root
    # then adds 3 and 8. Checking each result catches overflow early.
    return _finite(OPERATORS[op](evaluate(left, variables), evaluate(right, variables)))

