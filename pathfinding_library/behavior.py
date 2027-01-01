"""Compare next-node decisions outside the measured search budget."""
from heapq import heappop, heappush
from math import inf

from .compiler import prepare
from .expressions import InvalidPriority


def tree_size(expr):
    if not isinstance(expr, tuple):
        return 1
    # Count one operator plus both branches. g + 2*h has five nodes.
    return 1 + tree_size(expr[1]) + tree_size(expr[2])


def frontiers(grid, limit=32):
    """Sample live queue choices from a short Dijkstra replay on a training grid.

    Sort by (g, node) so equal priorities use the searcher's tie breaker.
    Store just (g, h) since positions in a snapshot identify distinct nodes.
    """
    # Replay Dijkstra to collect decisions every formula can try. These
    # snapshots come from training maps and do not consume a candidate’s budget.
    best = {grid.start: 0}
    heap = [(0, grid.start)]
    snapshots = []
    y, x = grid.goal
    # Limit sampling work even when very few steps offer multiple choices.
    for _ in range(4 * limit):
        if not heap or len(snapshots) == limit:
            break
        g, node = heappop(heap)
        # Skip an older queue entry if we already found a cheaper way here.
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
        # A frontier is the set of discovered cells still waiting to be explored.
        # A single option would force all formulas to agree, inflating similarity.
        if len(heap) >= 2:
            # Keep only current costs. Each option contains (cost so far, estimated
            # cost left). Sorting first makes equal scores break ties consistently.
            options = tuple((v, (abs(i-y) + abs(j-x)) * grid.cost_range[0])
                            for v, (i,j) in sorted(heap) if best[i,j] == v)
            if len(options) >= 2:
                snapshots.append(options)
    return snapshots


def decisions(expr, probes):
    """Index of the chosen node on each shared frontier."""
    fn = prepare(expr)
    # For each snapshot, return the index of the cell with the lowest score.
    # fn(*nodes[i]) unpacks a pair into fn(g, h). We compare indices because
    # two different formulas can give the same cell different numerical scores.
    return tuple(min(range(len(nodes)), key=lambda i: fn(*nodes[i]))
                 for nodes in probes)


def agreement(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Expected equally long, nonempty decision sequences")
    # zip pairs corresponding decisions. Each equality contributes 1 for
    # a match or 0 otherwise. Dividing by N turns that count into a fraction.
    # For example, 232 matches out of 250 gives 0.928.
    return sum(x == y for x, y in zip(a, b)) / len(a)


def similarity(first, second, probes):
    """Fraction of common decisions on a reusable sequence of frontiers."""
    # Save a generator’s contents so the second formula sees the same choices.
    probes = tuple(probes)
    return agreement(decisions(first, probes), decisions(second, probes))


def diverse_parents(eligible, probes, threshold, history):
    """Choose by fitness, breaking ties by size. Backfill if diversity runs out."""
    if not 0 < threshold <= 1:
        raise ValueError("similarity_threshold must be in (0, 1]")
    # Sort by higher fitness first, then fewer nodes. Negating the score
    # lets both rules use Python’s ordinary ascending sort.
    ranked = sorted(enumerate(eligible, 1), key=lambda item:
                    (-item[1][1], tree_size(item[1][0])))
    selected, signatures, deferred, skipped = [], [], [], []
    seen = set()
    for rank, (expr, score) in ranked:
        if expr in seen:
            continue
        seen.add(expr)
        try:
            # The signature records one choice per snapshot, in the same order for everyone.
            signature = decisions(expr, probes)
        except (ArithmeticError, InvalidPriority):
            continue
        candidate = (rank, expr, score)
        if probes and signatures:
            # Compare against every accepted parent. One close match is enough
            # to defer this candidate, so use the highest agreement, not the average.
            rate, match = max((agreement(signature, s), i)
                              for i, s in enumerate(signatures))
            # At the default 0.90, even exactly 9 agreements in 10 triggers deferral.
            if rate >= threshold:
                deferred.append(candidate)
                # Save the two leaderboard ranks and their agreement for run.json.
                skipped.append((rank, selected[match][0], rate))
                continue
        selected.append(candidate)
        signatures.append(signature)
        if len(selected) == 4:
            break
    # If only three different behaviors passed, take the best deferred tree
    # for the fourth slot. This preserves the 100-member reproduction plan.
    fallback = deferred[:4-len(selected)]
    selected.extend(fallback)
    if len(selected) < 4:
        raise ValueError("Four distinct eligible expressions are required")
    if history is not None:
        history.append(dict(top_four=eligible[:4], selected=selected,
                            probe_count=len(probes), skipped=skipped,
                            backfilled_ranks=[x[0] for x in fallback]))
    return [expr for _, expr, _ in selected]
