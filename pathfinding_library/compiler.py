"""Prepare a priority function before starting the search budget."""
import ast
from functools import lru_cache

from .expressions import _finite, evaluate

_BINARY = {"+": ast.Add, "-": ast.Sub, "*": ast.Mult, "/": ast.Div}


def _key(tree):
    # Tuple equality alone conflates 1, 1.0 and True, and signed zeros.
    if type(tree) is int:
        return ("int", tree)
    if type(tree) is float:
        return ("float", _finite(tree).hex())
    if type(tree) is str and tree in ("g", "h"):
        return ("var", tree)
    if type(tree) is tuple and len(tree) == 3:
        op, left, right = tree
        if type(op) is str and op in _BINARY:
            return (op, _key(left), _key(right))
    raise ValueError("Expected a numeric literal, g, h or a supported binary tree")


def _node(key):
    tag, value, *rest = key
    if tag == "var":
        return ast.Name(id=value, ctx=ast.Load())
    if tag == "int":
        return ast.Constant(value=value)
    if tag == "float":
        return ast.Constant(value=float.fromhex(value))
    operation = ast.BinOp(left=_node(value), op=_BINARY[tag](), right=_node(rest[0]))
    # Reject nonfinite intermediates even if the final answer would be finite.
    return ast.Call(func=ast.Name(id="_finite", ctx=ast.Load()), args=[operation], keywords=[])


@lru_cache(maxsize=1024)
def _build(key):
    # Only this fixed template is parsed. Tree data never becomes source text.
    template = ast.parse("lambda g, h: 0", mode="eval")
    template.body.body = _node(key)
    code = compile(ast.fix_missing_locations(template), "<priority>", "eval")
    return eval(code, {"__builtins__": {}, "_finite": _finite})


def prepare(expression, mode="compiled"):
    """Return a callable for finite numeric search inputs g and h."""
    if mode == "compiled":
        return _build(_key(expression))
    if mode == "interpreted":
        return lambda g, h: evaluate(expression, {"g": g, "h": h})
    raise ValueError("mode must be compiled or interpreted")
