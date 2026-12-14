"""Evaluate a compiled graph with an OpenFHE CKKS CryptoContext.

Lowering choices (both always on, both measured as wins):
  * lazy relinearisation: ct*ct products stay unrelinearised (EvalMultNoRelin)
    until they feed another product, a rotation or an output, so a sum of
    products is relinearised once;
  * merged rotations: a slot sum over a K-chunk vector adds the chunks first and
    rotates once (the sum is linear), instead of rotating every chunk.

Refresh nodes (threshold CKKS) are evaluated in rounds: the graph runs up to the
next round of independent refreshes, which go to the key holders in one batch.
"""

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .ir import refresh_layers


def _raw(ct):
    return getattr(ct, 'data', ct)


def execute(
    G,
    roots: Tuple[int, ...],
    bindings: Dict[str, Any],
    cc: Any,
    slot_count: int,
    refresh: Optional[Callable[[List[Any]], List[Any]]] = None,
):
    """Run the graph. `bindings` maps leaf names to a list of ciphertexts (vectors)
    or one ciphertext (scalars); openfhe-numpy arrays are unwrapped.

    refresh: a list of ciphertexts -> the same values freshly encrypted (one
    round with the key holders); needed when the graph has refresh nodes.

    Returns (outputs, stats): one entry per root, a list of raw ciphertexts for a
    vector root and a single ciphertext for a scalar root.
    """
    stats = dict(ctct=0, ptct=0, relin=0, sums=0, cheb=0, refresh=0, refresh_rounds=0, refresh_seconds=0.0, seconds=0.0)
    val: Dict[int, Any] = {}  # node -> ('c', float) | ('s', ct, pending) | ('v', [ct], pending)

    def relin_node(a):
        kind, x, pend = val[a]
        if pend:
            if kind == 's':
                stats['relin'] += 1
                val[a] = ('s', cc.Relinearize(x), False)
            else:
                stats['relin'] += len(x)
                val[a] = ('v', [cc.Relinearize(c) for c in x], False)
        return val[a]

    def chunks_of(v, k):
        return v[1] if v[0] == 'v' else [v[1]] * k

    def elementwise(a, b, fn, pend):
        if a[0] == 'v' or b[0] == 'v':
            k = len(a[1]) if a[0] == 'v' else len(b[1])
            return ('v', [fn(x, y) for x, y in zip(chunks_of(a, k), chunks_of(b, k))], pend)
        return ('s', fn(a[1], b[1]), pend)

    def map_ct(v, fn):
        return ('v', [fn(c) for c in v[1]], v[2]) if v[0] == 'v' else ('s', fn(v[1]), v[2])

    def run_refreshes(nodes):
        cts, where = [], []
        for n in nodes:
            v = relin_node(G.args(n)[0])
            group = v[1] if v[0] == 'v' else [v[1]]
            where.append((n, v[0], len(cts), len(group)))
            cts += group
        t = time.perf_counter()
        fresh = refresh(cts)
        stats['refresh_seconds'] += time.perf_counter() - t
        stats['refresh'] += len(cts)
        stats['refresh_rounds'] += 1
        for n, kind, i, k in where:
            val[n] = ('v', list(fresh[i : i + k]), False) if kind == 'v' else ('s', fresh[i], False)

    masks = {}

    def mask(key, values):
        """A plaintext vector (one-hot mask or padding), encoded once."""
        if key not in masks:
            masks[key] = cc.MakeCKKSPackedPlaintext([float(v) for v in values])
        return masks[key]

    def onehot(g):
        v = np.zeros(slot_count)
        v[g] = 1.0
        return mask(('onehot', g), v)

    topo = G.topo(roots)
    layer = refresh_layers(G, roots)
    if any(G.op(n) == 'refresh' for n in topo) and refresh is None:
        raise RuntimeError(
            "This program refreshes ciphertexts, which needs the threshold key holders "
            "(threshold CKKS); no refresh function was given."
        )
    index = {n: i for i, n in enumerate(topo)}
    order = sorted(topo, key=lambda n: (layer[n], G.op(n) != 'refresh', index[n]))
    # Drop each value after its last consumer, so that memory follows the
    # widest layer of the graph rather than its size (thousands of nodes in
    # comparison rules, each a ciphertext of several MB).
    position = {n: i for i, n in enumerate(order)}
    last_use: Dict[int, int] = {}
    for n in order:
        for a in G.args(n):
            last_use[a] = max(last_use.get(a, -1), position[n])
    for r in roots:
        last_use[r] = len(order)
    t0 = time.perf_counter()
    for pos, n in enumerate(order):
        op, args, attr = G.nodes[n]
        if op == 'refresh':
            if n not in val:
                run_refreshes([m for m in order if G.op(m) == 'refresh' and layer[m] == layer[n]])
        elif op == 'var':
            x = bindings[attr[0]]
            val[n] = ('v', [_raw(c) for c in x], False) if isinstance(x, (list, tuple)) else ('s', _raw(x), False)
        elif op == 'const':
            val[n] = ('c', attr, False)
        elif op == 'neg':
            val[n] = map_ct(val[args[0]], cc.EvalNegate)
        elif op == 'add':
            a, b = val[args[0]], val[args[1]]
            if a[0] == 'c':
                a, b = b, a
            if b[0] == 'c':
                c = b[1]
                val[n] = map_ct(a, lambda x: cc.EvalAdd(x, c))
            else:
                val[n] = elementwise(a, b, cc.EvalAdd, a[2] or b[2])
        elif op == 'mul':
            a, b = val[args[0]], val[args[1]]
            if a[0] == 'c' or b[0] == 'c':
                if a[0] == 'c':
                    a, b = b, a
                c = b[1]
                stats['ptct'] += len(a[1]) if a[0] == 'v' else 1
                val[n] = map_ct(a, lambda x: cc.EvalMult(x, c))
            else:
                a, b = relin_node(args[0]), relin_node(args[1])
                stats['ctct'] += max(len(a[1]) if a[0] == 'v' else 1, len(b[1]) if b[0] == 'v' else 1)
                val[n] = elementwise(a, b, cc.EvalMultNoRelin, True)
        elif op == 'sumslots':
            v = relin_node(args[0])
            cts = v[1] if v[0] == 'v' else [v[1]]
            acc = cts[0]
            for c in cts[1:]:
                acc = cc.EvalAdd(acc, c)
            stats['sums'] += 1
            val[n] = ('s', cc.EvalSum(acc, slot_count), False)
        elif op == 'barrier':
            val[n] = val[args[0]]
        elif op == 'pack':
            # sum_g onehot_g * a_g, plus the plaintext part (constants, padding)
            plain = np.full(slot_count, attr[0])
            plain[: len(args)] = 0.0
            acc = None
            for g, a in enumerate(args):
                v = val[a]
                if v[0] == 'c':
                    plain[g] = v[1]
                    continue
                term = cc.EvalMult(relin_node(a)[1], onehot(g))
                acc = term if acc is None else cc.EvalAdd(acc, term)
            stats['ptct'] += sum(1 for a in args if val[a][0] != 'c')
            if np.any(plain != 0.0):
                acc = cc.EvalAdd(acc, mask(('plain', n), plain))
            val[n] = ('s', acc, False)
        elif op == 'extract':
            v = relin_node(args[0])
            stats['ptct'] += 1
            stats['sums'] += 1
            val[n] = ('s', cc.EvalSum(cc.EvalMult(v[1], onehot(attr[0])), slot_count), False)
        elif op == 'cheb':
            v = relin_node(args[0])
            coeffs, lo, hi = attr
            # OpenFHE evaluates c0/2 + sum_k c_k T_k
            cs = [2 * coeffs[0]] + list(coeffs[1:])
            stats['cheb'] += len(v[1]) if v[0] == 'v' else 1
            val[n] = map_ct(v, lambda x: cc.EvalChebyshevSeries(x, cs, lo, hi))
        else:
            raise ValueError(op)
        for a in set(args):
            if last_use.get(a) == pos:
                val.pop(a, None)
    outputs = []
    for r in roots:
        v = relin_node(r)
        if v[0] == 'c':
            raise ValueError("An output of the aggregation is a plaintext constant.")
        outputs.append(v[1])
    stats['seconds'] = time.perf_counter() - t0
    return outputs, stats
