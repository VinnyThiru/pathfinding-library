"""Seeded subtree mutation for priority expressions."""

from random import Random

from .expressions import OPERATORS, Expression

LEAVES = ("g", "h", 0.5, 1, 2, 3, 5)


def _paths(tree, path=()):
    yield path
    if isinstance(tree, tuple):
        for index in (1, 2):
            yield from _paths(tree[index], path + (index,))


def _grow(rng, depth):
    if depth == 0 or rng.random() < 0.5:
        return rng.choice(LEAVES)
    return (rng.choice(tuple(OPERATORS)), _grow(rng, depth - 1),
            _grow(rng, depth - 1))


def mutate(tree: Expression, rng: Random, max_depth: int = 12) -> Expression:
    """Replace one uniformly chosen subtree, including possibly the root.

    Depth counts edges. Supply a valid parent within the limit. A mutation
    changes structure or values but may preserve mathematical equivalence.
    Reject undefined candidates when evaluating them on actual search inputs.
    """
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    paths = list(_paths(tree))
    if any(len(path) > max_depth for path in paths):
        raise ValueError("Parent exceeds max_depth")
    path = rng.choice(paths)
    node = tree
    for index in path:
        node = node[index]
    child = _grow(rng, max_depth - len(path))
    if child == node:
        child = rng.choice([leaf for leaf in LEAVES if leaf != node])

    def replace(current, remaining):
        if not remaining:
            return child
        op, left, right = current
        if remaining[0] == 1:
            return op, replace(left, remaining[1:]), right
        return op, left, replace(right, remaining[1:])

    return replace(tree, path)
