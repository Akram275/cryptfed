"""Order statistics over clients: sort, order_stat, median, trimmed_mean,
max_of and min_of.

Each is synthesised at trace time as a compare-exchange network on the
values (Batcher's odd-even merge sort, extended to any n by padding with
+infinity, so comparators that touch a padding wire are dropped). A
compare-exchange is a minimum and a maximum that share one |a - b| (see
dsl.maximum), so it costs one comparison. Only the comparators the requested
outputs depend on are evaluated: unused ones are never reached from the
outputs, and the compiler never sees them. The comparisons are then lowered,
optimised and, under threshold CKKS, refreshed like any other (see compare.py
and passes.place_refresh).

The values are entry-wise: for model vectors every coordinate is sorted
independently (the coordinate-wise median of Yin et al., ICML 2018); for
scalars (e.g. one score per client) it is an ordinary sort.

Errors: every comparison is exact up to precision * (hi - lo) / 2, and a value
goes through at most one comparison per layer of the network, so the error of
an output is at most (layers) * precision * (hi - lo) / 2. Near ties are where
it is reached: two values closer than the comparison's resolution come out as
a blend of the two, which for a median or a trimmed mean costs at most their gap.
"""
import functools
from typing import List, Sequence, Tuple

from .dsl import CompilationError, Encrypted, _domain, _extreme2, _precision, _span, _tree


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
                    if a // (2 * p) == b // (2 * p) and b < n:     # (b >= n: padding, +inf)
                        layer.append((a, b))
            if layer:
                layers.append(tuple(layer))
            k //= 2
        p *= 2
    return tuple(layers)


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
        raise CompilationError(f"{what}: all values must have the same shape (all model vectors or all "
                               f"scalars).")
    return xs


def _network(xs, outputs: Sequence[int], domain, precision, what):
    """Sorted wires at the given ranks (0 = smallest)."""
    xs = _values(xs, what)
    n = len(xs)
    span, p = _span(domain, what), _precision(precision, what)
    wires = list(xs)
    # Prune backwards: a comparator is needed if a later needed wire depends on it.
    layers = batcher_network(n)
    needed = set(outputs)
    keep = []
    for layer in reversed(layers):
        kept = [(i, j) for i, j in layer if i in needed or j in needed]
        for i, j in kept:
            needed |= {i, j}
        keep.append(kept)
    keep.reverse()
    for layer in keep:
        for i, j in layer:
            a, b = wires[i], wires[j]
            if not isinstance(a, Encrypted) and not isinstance(b, Encrypted):
                wires[i], wires[j] = min(a, b), max(a, b)
                continue
            if not isinstance(a, Encrypted):
                a, b = b, a
            wires[i], wires[j] = _extreme2(-1, a, b, span, p), _extreme2(1, a, b, span, p)
    t = next(x for x in xs if isinstance(x, Encrypted))._t
    t.notes.append(f"{what} of {n} values: {sum(len(layer) for layer in keep)} compare-exchanges in "
                   f"{sum(1 for layer in keep if layer)} layers")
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
