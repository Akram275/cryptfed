"""Order statistics over clients: sort, order_stat, median, trimmed_mean,
max_of and min_of.

Each is synthesised at trace time as a compare-exchange network on the
values: the shallowest, once pruned to the requested outputs, of Batcher's
odd-even merge sort (extended to any n by padding with +infinity, so
comparators that touch a padding wire are dropped), the fastest sorting
network known for n <= 20 (FAST_NETWORKS) and, for a minimum or a maximum, a
tournament tree. For 10 values the median takes 7 comparisons in a row
instead of Batcher's 10. A
compare-exchange is a minimum and a maximum that share one |a - b| (see
dsl.maximum), so it costs one comparison. Only the comparators the requested
outputs depend on are evaluated: unused ones are never reached from the
outputs, and the compiler never sees them. The comparisons are then lowered,
optimised and, under threshold CKKS, refreshed like any other (see compare.py
and passes.place_refresh).

The values are entry-wise: for model vectors every coordinate is sorted
independently (the coordinate-wise median of Yin et al., ICML 2018); for
scalars (e.g. one score per client) it is an ordinary sort.

Networks on scalars (one value per client: distances, scores) are only
recorded while tracing (netout nodes). lower_networks then batches the
networks that have the same shape and no dependence on each other, such as
Krum's n score networks, into one network on packed ciphertexts (one network
per slot): n networks cost the comparisons of one, plus one level to pack
the inputs and one to extract each output.

Errors: every comparison is exact up to precision * (hi - lo) / 2, and a value
goes through at most one comparison per layer of the network, so the error of
an output is at most (layers) * precision * (hi - lo) / 2. Near ties are where
it is reached: two values closer than the comparison's resolution come out as
a blend of the two, which for a median or a trimmed mean costs at most their gap.
"""

import functools
from typing import Dict, List, Sequence, Tuple

from .dsl import (
    CompilationError,
    DividedResult,
    Encrypted,
    _domain,
    _extreme2,
    _need,
    _precision,
    _span,
    _tree,
    divide_at_decryption,
    sign,
)


@functools.lru_cache(maxsize=None)
def batcher_network(n: int) -> Tuple[Tuple[Tuple[int, int], ...], ...]:
    """Comparators (i, j), i < j, of Batcher's odd-even merge sort for n wires,
    grouped in layers of independent comparators. Sorting ascending: after
    a comparator, wire i holds the minimum."""
    p2 = 1
    while p2 < n:
        p2 *= 2
    layers = []
    p = 1
    while p < p2:
        k = p
        while k >= 1:
            layer = []
            for j in range(k % p, p2 - k, 2 * k):
                for i in range(min(k, p2 - j - k)):
                    a, b = i + j, i + j + k
                    if a // (2 * p) == b // (2 * p) and b < n:  # (b >= n: padding, +inf)
                        layer.append((a, b))
            if layer:
                layers.append(tuple(layer))
            k //= 2
        p *= 2
    return tuple(layers)


#: Lowest-depth sorting networks known for 5 to 20 wires (B. Dobbelaere, "Smallest
#: and fastest sorting networks for a given number of inputs",
#: https://bertdobbelaere.github.io/sorting_networks.html, read 2026-12-15),
#: one string of comparators 'i:j' per layer. Checked on every 0/1 input
#: (tests/test_order.py), which by the 0-1 principle proves that they sort.
FAST_NETWORKS = {
    5: (
        '0:3 1:4',
        '0:2 1:3',
        '0:1 2:4',
        '1:2 3:4',
        '2:3',
    ),
    6: (
        '0:5 1:3 2:4',
        '1:2 3:4',
        '0:3 2:5',
        '0:1 2:3 4:5',
        '1:2 3:4',
    ),
    7: (
        '0:6 2:3 4:5',
        '0:2 1:4 3:6',
        '0:1 2:5 3:4',
        '1:2 4:6',
        '2:3 4:5',
        '1:2 3:4 5:6',
    ),
    8: (
        '0:2 1:3 4:6 5:7',
        '0:4 1:5 2:6 3:7',
        '0:1 2:3 4:5 6:7',
        '2:4 3:5',
        '1:4 3:6',
        '1:2 3:4 5:6',
    ),
    9: (
        '0:3 1:7 2:5 4:8',
        '0:7 2:4 3:8 5:6',
        '0:2 1:3 4:5 7:8',
        '1:4 3:6 5:7',
        '0:1 2:4 3:5 6:8',
        '2:3 4:5 6:7',
        '1:2 3:4 5:6',
    ),
    10: (
        '0:1 2:5 3:6 4:7 8:9',
        '0:6 1:8 2:4 3:9 5:7',
        '0:2 1:3 4:5 6:8 7:9',
        '0:1 2:7 3:5 4:6 8:9',
        '1:2 3:4 5:6 7:8',
        '1:3 2:4 5:7 6:8',
        '2:3 4:5 6:7',
    ),
    11: (
        '0:9 1:6 2:4 3:7 5:8',
        '0:1 3:5 4:10 6:9 7:8',
        '1:3 2:5 4:7 8:10',
        '0:4 1:2 3:7 5:9 6:8',
        '0:1 2:6 4:5 7:8 9:10',
        '2:4 3:6 5:7 8:9',
        '1:2 3:4 5:6 7:8',
        '2:3 4:5 6:7',
    ),
    12: (
        '0:8 1:7 2:6 3:11 4:10 5:9',
        '0:2 1:4 3:5 6:8 7:10 9:11',
        '0:1 2:9 4:7 5:6 10:11',
        '1:3 2:7 4:9 8:10',
        '0:1 2:3 4:5 6:7 8:9 10:11',
        '1:2 3:5 6:8 9:10',
        '2:4 3:6 5:8 7:9',
        '1:2 3:4 5:6 7:8 9:10',
    ),
    13: (
        '0:11 1:7 2:4 3:5 8:9 10:12',
        '0:2 3:6 4:12 5:7 8:10',
        '0:8 1:3 2:5 4:9 6:11 7:12',
        '0:1 2:10 3:8 4:6 9:11',
        '1:3 2:4 5:10 6:8 7:9 11:12',
        '1:2 3:4 5:8 6:9 7:10',
        '2:3 4:7 5:6 8:11 9:10',
        '4:5 6:7 8:9 10:11',
        '3:4 5:6 7:8 9:10',
    ),
    14: (
        '0:1 2:3 4:5 6:7 8:9 10:11 12:13',
        '0:2 1:3 4:8 5:9 10:12 11:13',
        '0:10 1:6 2:11 3:13 5:8 7:12',
        '1:4 2:8 3:6 5:11 7:10 9:12',
        '0:1 3:9 4:10 5:7 6:8 12:13',
        '1:5 2:4 3:7 6:10 8:12 9:11',
        '1:2 3:5 4:6 7:9 8:10 11:12',
        '2:3 4:5 6:7 8:9 10:11',
        '3:4 5:6 7:8 9:10',
    ),
    15: (
        '0:6 1:10 2:14 3:9 4:12 5:13 7:11',
        '0:7 2:5 3:4 6:11 8:10 9:12 13:14',
        '1:13 2:3 4:6 5:9 7:8 10:14 11:12',
        '0:3 1:4 5:7 6:13 8:9 10:11 12:14',
        '0:2 1:5 3:8 4:6 7:10 9:11 12:13',
        '0:1 2:5 3:10 4:8 6:7 9:12 11:13',
        '1:2 3:4 5:6 7:9 8:10 11:12',
        '3:5 4:6 7:8 9:10',
        '2:3 4:5 6:7 8:9 10:11',
    ),
    16: (
        '0:5 1:4 2:12 3:13 6:7 8:9 10:15 11:14',
        '0:2 1:10 3:6 4:7 5:14 8:11 9:12 13:15',
        '0:8 1:3 2:11 4:13 5:9 6:10 7:15 12:14',
        '0:1 2:4 3:8 5:6 7:12 9:10 11:13 14:15',
        '1:3 2:5 4:8 6:9 7:11 10:13 12:14',
        '1:2 3:5 4:11 6:8 7:9 10:12 13:14',
        '2:3 4:5 6:7 8:9 10:11 12:13',
        '4:6 5:7 8:10 9:11',
        '3:4 5:6 7:8 9:10 11:12',
    ),
    17: (
        '1:2 3:4 5:6 7:8 9:10 11:12 13:14 15:16',
        '1:3 2:4 5:7 6:8 9:11 10:12 13:15 14:16',
        '1:5 2:6 3:7 4:8 9:13 10:14 11:15 12:16',
        '0:3 1:13 2:10 4:7 5:11 6:12 8:9 14:15',
        '0:13 1:8 2:5 3:6 4:14 7:15 9:16 10:11',
        '0:1 2:8 3:4 5:10 6:13 7:11 12:14',
        '1:5 3:8 4:10 6:7 9:12 11:13',
        '1:2 4:6 5:8 7:10 9:11 12:14 13:15',
        '2:3 4:5 6:8 7:9 10:11 12:13 14:15',
        '3:4 5:6 7:8 9:10 11:12 13:14 15:16',
    ),
    18: (
        '0:6 1:10 2:15 3:5 4:9 7:16 8:13 11:17 12:14',
        '0:12 1:4 3:11 5:17 6:14 7:8 9:10 13:16',
        '1:13 2:7 4:16 6:9 8:11 10:15',
        '0:1 2:3 4:12 5:13 7:9 8:10 14:15 16:17',
        '0:2 1:11 3:4 5:7 6:16 10:12 13:14 15:17',
        '1:8 4:10 5:6 7:13 9:16 11:12',
        '1:3 2:5 4:7 6:8 9:11 10:13 12:15 14:16',
        '1:2 3:5 4:6 7:9 8:10 11:13 12:14 15:16',
        '2:3 5:8 6:7 9:12 10:11 14:15',
        '3:4 5:6 7:8 9:10 11:12 13:14',
        '4:5 6:7 8:9 10:11 12:13',
    ),
    19: (
        '0:1 2:3 4:5 6:7 8:10 11:12 13:14 15:16 17:18',
        '0:2 1:3 4:6 5:7 8:9 11:13 12:14 15:17 16:18',
        '0:4 1:5 2:6 3:7 9:10 11:15 12:16 13:17 14:18',
        '0:11 1:8 2:13 3:17 4:10 5:6 9:16 12:15',
        '1:2 3:13 4:12 5:14 6:16 7:10 8:15',
        '0:1 2:11 3:9 5:12 6:15 7:13 10:18 14:17',
        '1:4 3:8 5:11 6:9 7:12 10:13 14:15 16:17',
        '2:4 3:5 6:7 8:11 9:12 10:14 13:15',
        '2:3 4:5 6:8 7:9 10:11 12:14 13:16 15:17',
        '1:2 4:6 5:8 7:10 9:11 12:13 14:16',
        '3:4 5:6 7:8 9:10 11:12 13:14 15:16',
    ),
    20: (
        '0:12 1:13 2:14 3:15 4:16 5:17 6:18 7:19 8:10 9:11',
        '0:2 1:3 4:6 5:7 8:9 10:11 12:14 13:15 16:18 17:19',
        '0:1 2:3 4:5 6:7 12:13 14:15 16:17 18:19',
        '0:4 1:12 2:16 3:17 5:8 6:9 7:18 10:13 11:14 15:19',
        '1:6 3:10 4:5 7:11 8:12 9:16 13:18 14:15',
        '0:4 2:8 3:9 6:7 10:16 11:17 12:13 15:19',
        '1:4 3:6 5:8 7:10 9:12 11:14 13:16 15:18',
        '2:3 4:5 6:8 7:9 10:12 11:13 14:15 16:17',
        '2:4 3:6 5:7 8:10 9:11 12:14 13:16 15:17',
        '1:2 3:5 6:7 8:9 10:11 12:13 14:16 17:18',
        '3:4 5:6 7:8 9:10 11:12 13:14 15:16',
    ),
}


def _values(xs, what):
    xs = list(xs)
    if not xs:
        raise CompilationError(f"{what} needs at least one value.")
    enc = [x for x in xs if isinstance(x, Encrypted)]
    if not enc:
        raise CompilationError(f"{what} needs encrypted values (use numpy for plaintext ones).")
    t = enc[0]._t
    for x in enc:
        if x._t is not t:
            raise CompilationError("Values from two different aggregation traces were mixed.")
    if len({x.shape for x in enc}) > 1:
        raise CompilationError(f"{what}: all values must have the same shape (all model vectors or all " f"scalars).")
    return xs


@functools.lru_cache(maxsize=None)
def fast_network(n: int):
    """The lowest-depth sorting network known for n wires (FAST_NETWORKS), or None."""
    layers = FAST_NETWORKS.get(n)
    if layers is None:
        return None
    return tuple(tuple(tuple(int(w) for w in c.split(':')) for c in layer.split()) for layer in layers)


def tournament(n: int, rank: int):
    """A balanced tree of comparators bringing the minimum (rank 0) or the
    maximum (rank n - 1) to its wire: ceil(log2 n) layers, n - 1 comparators."""
    wires = list(range(n)) if rank == 0 else list(range(n))[::-1]
    layers = []
    while len(wires) > 1:
        layer, nxt = [], []
        for k in range(0, len(wires) - 1, 2):
            a, b = sorted((wires[k], wires[k + 1]))
            layer.append((a, b))
            nxt.append(a if rank == 0 else b)
        if len(wires) % 2:
            nxt.append(wires[-1])
        layers.append(tuple(layer))
        wires = nxt
    return tuple(layers)


def _prune(network, outputs):
    needed = set(outputs)
    keep = []
    for layer in reversed(network):
        kept = [(i, j) for i, j in layer if i in needed or j in needed]
        for i, j in kept:
            needed |= {i, j}
        keep.append(kept)
    keep.reverse()
    return keep


def network_depth(layers) -> int:
    """Comparators on the longest path of the network (its comparison depth)."""
    depth: Dict[int, int] = {}
    for layer in layers:
        for i, j in layer:
            depth[i] = depth[j] = max(depth.get(i, 0), depth.get(j, 0)) + 1
    return max(depth.values(), default=0)


def pruned_network(n: int, outputs) -> List[List[Tuple[int, int]]]:
    """A network for n wires bringing the sorted values to the wires `outputs`,
    with only the comparators those wires depend on (backwards from them).
    The shallowest (then smallest) of Batcher's network, the fastest known
    sorting network (FAST_NETWORKS) and, for the minimum or the maximum
    alone, a tournament tree, each pruned this way."""
    outputs = sorted(set(outputs))
    networks = [batcher_network(n)]
    if fast_network(n) is not None:
        networks.append(fast_network(n))
    if n > 1 and outputs in ([0], [n - 1]):
        networks.append(tournament(n, outputs[0]))
    pruned = [_prune(net, outputs) for net in networks]
    return min(pruned, key=lambda layers: (network_depth(layers), sum(len(layer) for layer in layers)))


def _network(xs, outputs: Sequence[int], domain, precision, what):
    """Sorted wires at the given ranks (0 = smallest)."""
    xs = _values(xs, what)
    n = len(xs)
    span, p = _span(domain, what), _precision(precision, what)
    t = next(x for x in xs if isinstance(x, Encrypted))._t
    if next(x for x in xs if isinstance(x, Encrypted)).shape == 'scalar':
        # recorded, built (and batched with similar networks) by lower_networks
        G = t.G
        nodes = [x.node if isinstance(x, Encrypted) else G.const(float(x)) for x in xs]
        lo, hi = span if span is not None else (None, None)
        return [Encrypted(t, G.netout(nodes, k, lo, hi, p)) for k in outputs]
    wires = list(xs)
    keep = pruned_network(n, outputs)
    for layer in keep:
        for i, j in layer:
            a, b = wires[i], wires[j]
            if not isinstance(a, Encrypted) and not isinstance(b, Encrypted):
                wires[i], wires[j] = min(a, b), max(a, b)
                continue
            if not isinstance(a, Encrypted):
                a, b = b, a
            wires[i], wires[j] = _extreme2(-1, a, b, span, p), _extreme2(1, a, b, span, p)
    t.notes.append(
        f"{what} of {n} values: {sum(len(layer) for layer in keep)} compare-exchanges in "
        f"{network_depth(keep)} layers"
    )
    return [wires[k] for k in outputs]


def sort(xs, domain=None, precision: float = 1e-3) -> List[Encrypted]:
    """The values in increasing order, entry-wise (a compare-exchange network).

    domain = (lo, hi) bounds every value; without it the compiler derives one
    from value_bound. precision: error of each comparison, as a fraction of
    (hi - lo) / 2."""
    n = len(list(xs))
    return _network(xs, list(range(n)), domain, precision, 'sort')


def order_stat(xs, k: int, domain=None, precision: float = 1e-3) -> Encrypted:
    """The k-th smallest value entry-wise (k = 0: minimum, k = len(xs) - 1:
    maximum), with only the comparators that rank needs."""
    xs = list(xs)
    k = int(k)
    if not -len(xs) <= k < len(xs):
        raise CompilationError(f"order_stat: rank {k} is out of range for {len(xs)} values.")
    return _network(xs, [k % len(xs)], domain, precision, 'order_stat')[0]


def median(xs, domain=None, precision: float = 1e-3) -> Encrypted:
    """The entry-wise median (the mean of the two middle values for an even
    count): the coordinate-wise median aggregation of Yin et al. (2018)."""
    xs = list(xs)
    n = len(xs)
    if n % 2:
        return _network(xs, [n // 2], domain, precision, 'median')[0]
    lo, hi = _network(xs, [n // 2 - 1, n // 2], domain, precision, 'median')
    return (lo + hi) * 0.5


def trimmed_mean(xs, trim, domain=None, precision: float = 1e-3) -> Encrypted:
    """The entry-wise mean after removing the `trim` smallest and `trim` largest
    values (an int), or a fraction of them on each side (a float below 0.5,
    rounded down): the coordinate-wise trimmed mean of Yin et al. (2018)."""
    xs = list(xs)
    n = len(xs)
    if isinstance(trim, float) and not float(trim).is_integer():
        if not 0 <= trim < 0.5:
            raise CompilationError("trimmed_mean: a fraction must be in [0, 0.5).")
        k = int(trim * n)
    else:
        k = int(trim)
    if not 0 <= k or not 2 * k < n:
        raise CompilationError(f"trimmed_mean: cannot remove {k} values from each end of {n}.")
    if k == 0:
        return sum(xs[1:], xs[0]) * (1.0 / n)
    kept = _network(xs, list(range(k, n - k)), domain, precision, 'trimmed_mean')
    return sum(kept[1:], kept[0]) * (1.0 / (n - 2 * k))


def max_of(xs, domain=None, precision: float = 1e-3) -> Encrypted:
    """The entry-wise maximum of the values, as a balanced tree (log2 n
    comparisons deep)."""
    xs = _values(xs, 'max_of')
    if len(xs) == 1:
        return xs[0]
    return _tree(1, xs, _span(domain, 'max_of'), _precision(precision, 'max_of'))


def min_of(xs, domain=None, precision: float = 1e-3) -> Encrypted:
    """The entry-wise minimum of the values, as a balanced tree."""
    xs = _values(xs, 'min_of')
    if len(xs) == 1:
        return xs[0]
    return _tree(-1, xs, _span(domain, 'min_of'), _precision(precision, 'min_of'))


# ------------------------------------------------------------------ selection (Krum)
def _weights(scores, threshold, span_hi, width, tolerance, lo, what):
    """1 where score <= threshold - tolerance / 4, 0 where score >= threshold +
    tolerance / 4: one packed sign, then one extraction per score."""
    t = scores[0]._t
    G = t.G
    packed = Encrypted(t, G.pack([s.node for s in scores], pad=lo))
    gap = (tolerance / 4) / span_hi
    if not 0 < gap < 1:
        raise CompilationError(f"{what}: tolerance {tolerance:g} must be smaller than twice the score range.")
    st = sign(threshold - packed, domain=(-span_hi, span_hi), precision=gap)
    w = st * 0.5 + 0.5
    return [Encrypted(t, G.extract(w.node, g)) for g in range(len(scores))]


def _score_domain(scores, domain, tolerance, what):
    scores = list(scores)
    if len(scores) < 2:
        raise CompilationError(f"{what} needs at least two scores.")
    for x in scores:
        _need(x, what)
        if x.shape != 'scalar':
            raise CompilationError(f"{what} compares scalars (one score per client), not model vectors.")
    if domain is None:
        raise CompilationError(
            f"{what} needs domain=(lo, hi), a bound on the scores: the comparisons "
            f"and the tolerance are relative to it."
        )
    lo, hi = _domain(domain, what)
    tolerance = float(tolerance)
    if not tolerance > 0:
        raise CompilationError(f"{what}: tolerance must be positive.")
    return scores, lo, hi, tolerance


def _cmp_precision(precision, tolerance, lo, hi):
    """Error of each comparison of the threshold's network: an eighth of the
    tolerance, unless a finer precision is asked for."""
    p = min(1e-3, tolerance / (8 * (hi - lo) / 2)) if precision is None else float(precision)
    return max(p, 1e-6)


def argmin(scores, tolerance: float, domain=None, precision=None) -> List[Encrypted]:
    """Selection weights for the smallest score (Krum): about 1 for the scores
    within tolerance / 4 of the minimum, 0 for those more than 3/4 tolerance
    above it, and a partial weight in between, so near-tied scores share the
    selection instead of one being picked at random. Use with select().

    domain = (lo, hi) bounds the scores (required). precision: error of each
    comparison finding the minimum (default: tolerance / 8)."""
    scores, lo, hi, tol = _score_domain(scores, domain, tolerance, 'argmin')
    p = _cmp_precision(precision, tol, lo, hi)
    m = order_stat(scores, 0, domain=(lo, hi), precision=p)
    return _weights(scores, m + tol / 2, (hi - lo) + tol, hi - lo, tol, lo, 'argmin')


def smallest(scores, k: int, tolerance: float, domain=None, precision=None) -> List[Encrypted]:
    """Selection weights for the k smallest scores (Multi-Krum): 1 for the
    scores up to the k-th smallest (within tolerance / 4), 0 for those more than
    3/4 tolerance above it. Near ties at the k-th place share the selection, so
    the weights may add up to more than k. See argmin()."""
    scores, lo, hi, tol = _score_domain(scores, domain, tolerance, 'smallest')
    k = int(k)
    if not 1 <= k <= len(scores):
        raise CompilationError(f"smallest: k must be between 1 and {len(scores)}.")
    if k == len(scores):
        return [Encrypted(scores[0]._t, scores[0]._t.G.const(1.0)) for _ in scores]
    p = _cmp_precision(precision, tol, lo, hi)
    kth = order_stat(scores, k - 1, domain=(lo, hi), precision=p)
    return _weights(scores, kth + tol / 2, (hi - lo) + tol, hi - lo, tol, lo, 'smallest')


def select(weights, values) -> DividedResult:
    """sum_i w_i v_i / sum_i w_i: the weighted mean of the selected values
    (divided after decryption, see divide_at_decryption)."""
    weights, values = list(weights), list(values)
    if len(weights) != len(values) or not weights:
        raise CompilationError("select needs one weight per value.")
    num = sum((w * v for w, v in zip(weights[1:], values[1:])), weights[0] * values[0])
    den = sum(weights[1:], weights[0])
    if not isinstance(den, Encrypted):
        return num * (1.0 / float(den))
    return divide_at_decryption(num, den)


# ------------------------------------------------------------------ lowering
#: Batch independent networks of the same shape into packed ciphertexts (off:
#: every network runs on its own scalars; for comparisons)
BATCH_NETWORKS = True


def _compare_exchange(G, a, b, lo, hi, p):
    s = G.mul(G.add(a, b), G.const(0.5))
    d = G.compare('abs', G.sub(a, b), lo, hi, p, 0.5)
    return G.sub(s, d), G.add(s, d)


def lower_networks(G, roots):
    """Build the networks recorded as netout nodes. Networks with the same
    number of inputs, domain and precision, none of which depends on another,
    run as one network on packed ciphertexts. Returns (roots, notes)."""
    topo = G.topo(roots)
    if not any(G.op(n) == 'netout' for n in topo):
        return roots, []
    gen = {}
    for n in topo:
        gen[n] = max((gen[a] for a in G.args(n)), default=0) + (G.op(n) == 'netout')
    index = {n: i for i, n in enumerate(topo)}
    order = sorted(topo, key=lambda n: (gen[n], G.op(n) != 'netout', index[n]))
    groups: Dict[tuple, Dict[tuple, set]] = {}
    for n in topo:
        if G.op(n) == 'netout':
            rank, lo, hi, p = G.attr(n)
            key = (gen[n], len(G.args(n)), lo, hi, p) + (() if BATCH_NETWORKS else (G.args(n),))
            groups.setdefault(key, {}).setdefault(G.args(n), set()).add(rank)
    new, built, notes = {}, {}, []
    for n in order:
        op, args, attr = G.nodes[n]
        if op == 'netout':
            key = (gen[n], len(args), attr[1], attr[2], attr[3]) + (() if BATCH_NETWORKS else (args,))
            if key not in built:
                built[key] = _build_group(G, key, groups[key], new, notes)
            new[n] = built[key][(args, attr[0])]
        elif args:
            new[n] = G.rebuild(op, [new[a] for a in args], attr)
        else:
            new[n] = n
    return merge_extracts(G, tuple(new[r] for r in roots)), notes


def _build_group(G, key, members, new, notes):
    _, n, lo, hi, p = key[:5]
    ranks = sorted(set().union(*members.values()))
    layers = pruned_network(n, ranks)
    comparators = sum(len(layer) for layer in layers)
    depth_layers = network_depth(layers)
    nets = list(members)
    if len(nets) == 1:
        wires = [new[a] for a in nets[0]]
    else:
        # one network per slot
        wires = [G.pack([new[net[w]] for net in nets], 0.0) for w in range(n)]
    for layer in layers:
        for i, j in layer:
            wires[i], wires[j] = _compare_exchange(G, wires[i], wires[j], lo, hi, p)
    out = {}
    for g, net in enumerate(nets):
        for k in members[net]:
            out[(net, k)] = wires[k] if len(nets) == 1 else G.extract(wires[k], g)
    what = (
        f"{len(nets)} networks of {n} values, batched in one ciphertext"
        if len(nets) > 1
        else f"a network of {n} values"
    )
    notes.append(f"{what}: {comparators} compare-exchanges in {depth_layers} layers")
    return out


def merge_extracts(G, roots):
    """Extraction is linear: extract(P, g) + extract(Q, g) = extract(P + Q, g).
    Sums of the outputs of batched networks (Krum's scores) then cost one
    extraction per network. Only extractions used by nothing else are merged,
    so no extraction is duplicated (negations and constant factors stay
    outside: they cost nothing on the extracted value)."""
    users = G.users(roots)
    new = {}
    for n in G.topo(roots):
        op, args, attr = G.nodes[n]
        if not args:
            new[n] = n
            continue
        a = [new[x] for x in args]
        if (
            op == 'add'
            and all(G.op(x) == 'extract' for x in a)
            and G.attr(a[0]) == G.attr(a[1])
            and all(len(users.get(x, ())) == 1 for x in args)
        ):
            r = G.extract(G.add(G.args(a[0])[0], G.args(a[1])[0]), G.attr(a[0])[0])
        else:
            r = G.rebuild(op, a, attr)
        new[n] = r
    return tuple(new[r] for r in roots)
