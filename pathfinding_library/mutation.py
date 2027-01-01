"""Seeded subtree mutation for priority expressions."""

from random import Random

from .expressions import OPERATORS, Expression

# A leaf ends a branch. Small constants let evolution try offsets or
# scalings such as h + 1 or 0.5*g without building them from scratch.
LEAVES = ("g", "h", 0.5, 1, 2, 3, 5)


def _paths(tree, path=()):
    # Yield one address at a time. () means the whole tree, (1,) its left
    # branch, and (2, 1) the left child of the right branch.
    yield path
    if isinstance(tree, tuple):
        for index in (1, 2):
            yield from _paths(tree[index], path + (index,))


def _grow(rng, depth):
    # Each new operator uses one level of the remaining depth allowance.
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
    # Pick a location uniformly from all tree nodes, including the root.
    path = rng.choice(paths)
    node = tree
    for index in path:
        node = node[index]
    # A location three edges down in a depth-12 tree leaves nine edges
    # available to the new subtree.
    child = _grow(rng, max_depth - len(path))
    # If we drew the original subtree, force a visible change. A different
    # tree can still choose the same cells as its parent.
    if child == node:
        child = rng.choice([leaf for leaf in LEAVES if leaf != node])

    # Rebuild only the ancestors of the changed branch. The original tuples
    # remain intact, so the parent can be reused for other children.
    def replace(current, remaining):
        if not remaining:
            return child
        op, left, right = current
        if remaining[0] == 1:
            return op, replace(left, remaining[1:]), right
        return op, left, replace(right, remaining[1:])

    return replace(tree, path)
