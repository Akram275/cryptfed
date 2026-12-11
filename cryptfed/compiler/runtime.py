"""Evaluate a compiled graph with an OpenFHE CKKS CryptoContext.

Lowering choices (both always on, both measured as wins):
  * lazy relinearisation: ct*ct products stay unrelinearised (EvalMultNoRelin)
    until they feed another product, a rotation or an output, so a sum of
    products is relinearised once;
  * merged rotations: a slot sum over a K-chunk vector adds the chunks first and
    rotates once (the sum is linear), instead of rotating every chunk.
"""
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def _raw(ct):
    return getattr(ct, 'data', ct)


def execute(G, roots: Tuple[int, ...], bindings: Dict[str, Any], cc: Any, slot_count: int):
    """Run the graph. `bindings` maps leaf names to a list of ciphertexts (vectors)
    or one ciphertext (scalars); openfhe-numpy arrays are unwrapped.

    Returns (outputs, stats): one entry per root, a list of raw ciphertexts for a
    vector root and a single ciphertext for a scalar root.
    """
    stats = dict(ctct=0, ptct=0, relin=0, sums=0, cheb=0, seconds=0.0)
    val = {}  # node -> ('c', float) | ('s', ct, pending) | ('v', [ct], pending)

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

    t0 = time.perf_counter()
    for n in G.topo(roots):
        op, args, attr = G.nodes[n]
        if op == 'var':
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
        elif op == 'cheb':
            v = relin_node(args[0])
            coeffs, lo, hi = attr
            # OpenFHE evaluates c0/2 + sum_k c_k T_k
            cs = [2 * coeffs[0]] + list(coeffs[1:])
            stats['cheb'] += len(v[1]) if v[0] == 'v' else 1
            val[n] = map_ct(v, lambda x: cc.EvalChebyshevSeries(x, cs, lo, hi))
        else:
            raise ValueError(op)
    outputs = []
    for r in roots:
        v = relin_node(r)
        if v[0] == 'c':
            raise ValueError("An output of the aggregation is a plaintext constant.")
        outputs.append(v[1])
    stats['seconds'] = time.perf_counter() - t0
    return outputs, stats
