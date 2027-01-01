"""Prepare a priority function before starting the search budget."""
import ast
from functools import lru_cache

from .expressions import _finite, evaluate

# An AST is Python’s tree representation of code. Each allowed operation
# has a corresponding Python node type, such as ast.Add for addition.
_BINARY = {"+": ast.Add, "-": ast.Sub, "*": ast.Mult, "/": ast.Div}


def _key(tree):
    # Tuple equality alone conflates 1, 1.0 and True, and signed zeros.
    if type(tree) is int:
        return ("int", tree)
    if type(tree) is float:
        # Hex preserves the precise floating-point value when building a cache key.
        return ("float", _finite(tree).hex())
    if type(tree) is str and tree in ("g", "h"):
        return ("var", tree)
    if type(tree) is tuple and len(tree) == 3:
        op, left, right = tree
        if type(op) is str and op in _BINARY:
            return (op, _key(left), _key(right))
    raise ValueError("Expected a numeric literal, g, h or a supported binary tree")


def _node(key):
    # A leaf has a tag and value. For a branch, tag is the operator, value
    # holds the left subtree and rest[0] holds the right subtree.
    tag, value, *rest = key
    if tag == "var":
        return ast.Name(id=value, ctx=ast.Load())
    if tag == "int":
        return ast.Constant(value=value)
    if tag == "float":
        return ast.Constant(value=float.fromhex(value))
    # Build both sides recursively, preserving parentheses and operand order.
    operation = ast.BinOp(left=_node(value), op=_BINARY[tag](), right=_node(rest[0]))
    # Reject nonfinite intermediates even if the final answer would be finite.
    return ast.Call(func=ast.Name(id="_finite", ctx=ast.Load()), args=[operation], keywords=[])


# Remember up to 1,024 compiled formulas. Repeated calls with the same
# key can reuse a function instead of compiling the tree again.
@lru_cache(maxsize=1024)
def _build(key):
    # Only this fixed template is parsed. Tree data never becomes source text.
    template = ast.parse("lambda g, h: 0", mode="eval")
    # Replace the placeholder zero with the validated arithmetic tree.
    template.body.body = _node(key)
    code = compile(ast.fix_missing_locations(template), "<priority>", "eval")
    # Evaluating this lambda creates the function. The search will supply
    # g and h later. Only the finite-value check is exposed to the function.
    return eval(code, {"__builtins__": {}, "_finite": _finite})


def prepare(expression, mode="compiled"):
    """Return a callable for finite numeric search inputs g and h."""
    if mode == "compiled":
        return _build(_key(expression))
    # This alternative calls the original recursive evaluator for every node.
    # Both modes expose the same two-argument function to the search.
    if mode == "interpreted":
        return lambda g, h: evaluate(expression, {"g": g, "h": h})
    raise ValueError("mode must be compiled or interpreted")
