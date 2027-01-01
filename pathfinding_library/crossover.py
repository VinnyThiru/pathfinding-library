"""Seeded subtree crossover for valid expression trees."""

from random import Random

from .expressions import Expression


def _subtrees(tree, path=()):
    # Yield both the address and the expression at that address. A donor
    # can be a single constant or a whole branch.
    yield path, tree
    if isinstance(tree, tuple):
        for index in (1, 2):
            yield from _subtrees(tree[index], path + (index,))


def _depth(tree):
    if not isinstance(tree, tuple):
        return 0
    # Depth counts edges along the longest route from the root to a leaf.
    return 1 + max(_depth(tree[1]), _depth(tree[2]))


def _replace(tree, path, donor):
    if not path:
        return donor
    op, left, right = tree
    # Move left for 1 or right for 2. path[1:] removes the step just taken.
    if path[0] == 1:
        return op, _replace(left, path[1:], donor), right
    return op, left, _replace(right, path[1:], donor)


def crossover(first: Expression, second: Expression, rng: Random,
              max_depth: int = 12) -> Expression:
    """Graft a subtree from one parent into the other.

    Sample uniformly among feasible grafts in the chosen direction that
    differ from both parents. Try the reverse direction if needed. When
    neither works (e.g. two leaves), return the first parent unchanged.
    Depth counts edges. Arithmetic validity is checked during evaluation.
    """
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    if max(_depth(first), _depth(second)) > max_depth:
        raise ValueError("Parent exceeds max_depth")

    # For example, replacing h in g + h with a donor 2*h gives g + 2*h.
    # Try swapping source and base only if this direction has no legal graft.
    for base, source in ((first, second), (second, first)):
        donors = [(node, _depth(node)) for _, node in _subtrees(source)]
        choices = []
        for path, old in _subtrees(base):
            if not path:  # Keep the base operator.
                continue
            for donor, depth in donors:
                # The insertion depth plus the donor depth must fit under max_depth.
                if donor == old or len(path) + depth > max_depth:
                    continue
                child = _replace(base, path, donor)
                if child != source:
                    choices.append(child)
        if choices:
            # Each legal graft gets a chance. Different grafts may give the same tree.
            return rng.choice(choices)
    # Two single leaves have no branch below the root to replace.
    return first
