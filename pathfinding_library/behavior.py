"""Compare next-node decisions outside the measured search budget."""
from heapq import heappop, heappush
from math import inf

from .compiler import prepare
from .expressions import InvalidPriority


def tree_size(expr):
    if not isinstance(expr, tuple):
        return 1
    return 1 + tree_size(expr[1]) + tree_size(expr[2])


def frontiers(grid, limit=32):
    """Sample live queue choices from a short Dijkstra replay on a training grid.

    Sort by (g, node) so equal priorities use the searcher's tie breaker.
    Store just (g, h) since positions in a snapshot identify distinct nodes.
    """
    best = {grid.start: 0}
    heap = [(0, grid.start)]
    snapshots = []
    y, x = grid.goal
    for _ in range(4 * limit):
        if not heap or len(snapshots) == limit:
            break
        g, node = heappop(heap)
        if best[node] != g:
            continue
        if node == grid.goal:
            break
        r, c = node
        for i, j in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            if not (0 <= i < len(grid.costs) and 0 <= j < len(grid.costs[i])):
                continue
            cost = grid.costs[i][j]
            if cost is not None and g + cost < best.get((i,j), inf):
                best[i,j] = g + cost
                heappush(heap, (g + cost, (i,j)))
        if len(heap) >= 2:
            options = tuple((v, (abs(i-y) + abs(j-x)) * grid.cost_range[0])
                            for v, (i,j) in sorted(heap) if best[i,j] == v)
            if len(options) >= 2:
                snapshots.append(options)
    return snapshots


def decisions(expr, probes):
    """Index of the chosen node on each shared frontier."""
    fn = prepare(expr)
    return tuple(min(range(len(nodes)), key=lambda i: fn(*nodes[i]))
                 for nodes in probes)


def agreement(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Expected equally long, nonempty decision sequences")
    return sum(x == y for x, y in zip(a, b)) / len(a)


def similarity(first, second, probes):
    """Fraction of common decisions on a reusable sequence of frontiers."""
    probes = tuple(probes)
    return agreement(decisions(first, probes), decisions(second, probes))


def diverse_parents(eligible, probes, threshold, history):
    """Choose by fitness, breaking ties by size. Backfill if diversity runs out."""
    if not 0 < threshold <= 1:
        raise ValueError("similarity_threshold must be in (0, 1]")
    ranked = sorted(enumerate(eligible, 1), key=lambda item:
                    (-item[1][1], tree_size(item[1][0])))
    selected, signatures, deferred, skipped = [], [], [], []
    seen = set()
    for rank, (expr, score) in ranked:
        if expr in seen:
            continue
        seen.add(expr)
        try:
            signature = decisions(expr, probes)
        except (ArithmeticError, InvalidPriority):
            continue
        candidate = (rank, expr, score)
        if probes and signatures:
            rate, match = max((agreement(signature, s), i)
                              for i, s in enumerate(signatures))
            if rate >= threshold:
                deferred.append(candidate)
                skipped.append((rank, selected[match][0], rate))
                continue
        selected.append(candidate)
        signatures.append(signature)
        if len(selected) == 4:
            break
    fallback = deferred[:4-len(selected)]
    selected.extend(fallback)
    if len(selected) < 4:
        raise ValueError("Four distinct eligible expressions are required")
    if history is not None:
        history.append(dict(top_four=eligible[:4], selected=selected,
                            probe_count=len(probes), skipped=skipped,
                            backfilled_ranks=[x[0] for x in fallback]))
    return [expr for _, expr, _ in selected]
