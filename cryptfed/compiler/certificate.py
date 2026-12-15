"""Lower bound on the multiplicative depth of any circuit computing a rule.

A ciphertext product at most doubles the degree of a polynomial in the
encrypted inputs, and additions, rotations and constant additions do not
raise it. A circuit of depth L therefore computes polynomials of degree at
most 2^L, and a rule of degree D needs depth at least ceil(log2 D).

CKKS also spends a level on every product by a plaintext constant. Additions
only make integer coefficients, and adding a constant changes no term of
the top degree, so a top-degree term with a non-integer coefficient (a
weight 1/n, a polynomial coefficient) needs a product by a non-integer
constant on the way. Counting that product as one more degree (it costs one
level, and 2^L >= d implies 2^(L+1) >= d + 1) gives, by induction on the
circuit, the bound ceil(log2(D + 1)) for such rules.

The degree is the formal degree of the graph: exact unless terms of the top
degree cancel (x * y - y * x), which the bound cannot see; weighted sums of
clients and polynomials with a non-zero leading coefficient do not.
Comparisons and approx() count as the polynomials they are lowered to, so
the bound holds for the chosen approximation, not for the exact function.
"""

import math
from typing import Dict, Tuple

import numpy as np

from .ir import cheb_depth


def _is_integer(c: float) -> bool:
    return float(c).is_integer()


def degrees(G, roots) -> Dict[int, Tuple[int, bool]]:
    """Formal degree of every node in the encrypted inputs, and whether its
    top-degree coefficients are all integers."""
    out: Dict[int, Tuple[int, bool]] = {}
    for n in G.topo(tuple(roots)):
        op, args, attr = G.nodes[n]
        if not G.enc(n):
            out[n] = (0, True)
        elif op == 'var':
            out[n] = (1, True)
        elif op == 'mul':
            a, b = args
            if G.enc(a) and G.enc(b):
                (da, ia), (db, ib) = out[a], out[b]
                out[n] = (da + db, ia and ib)
            else:
                c, x = (a, b) if G.is_const(a) else (b, a)
                d, i = out[x]
                out[n] = (d, i and _is_integer(G.cval(c)))
        elif op == 'add':
            ds = [out[a] for a in args if G.enc(a)]
            top = max(d for d, _ in ds)
            out[n] = (top, all(i for d, i in ds if d == top))
        elif op == 'cheb':
            coeffs, lo, hi = attr
            d, i = out[args[0]]
            series = np.polynomial.Chebyshev(coeffs, domain=[lo, hi])
            power = np.trim_zeros(series.convert(kind=np.polynomial.Polynomial).coef, 'b')
            k = len(power) - 1
            out[n] = (k * d, (i or k == 0) and (k == 0 or _is_integer(power[-1])))
        else:
            # neg, sumslots, barrier, pack, extract (0/1 masks), refresh, netout:
            # the degree of the operands
            ds = [out[a] for a in args if G.enc(a)]
            top = max(d for d, _ in ds)
            out[n] = (top, all(i for d, i in ds if d == top))
    return out


def total_depths(G, roots) -> Dict[int, int]:
    """Multiplicative depth of every node, counting through refreshes."""
    out: Dict[int, int] = {}
    for n in G.topo(tuple(roots)):
        op, args, attr = G.nodes[n]
        enc = [out[a] for a in args if G.enc(a)]
        if op == 'refresh':
            out[n] = enc[0]
        elif not G.enc(n) or op in ('var', 'const'):
            out[n] = 0
        elif op == 'mul':
            a, b = args
            if G.enc(a) and G.enc(b):
                out[n] = max(enc) + 1
            else:
                c = a if G.is_const(a) else b
                out[n] = enc[0] + (0 if abs(G.cval(c)) == 1.0 else 1)
        elif op in ('pack', 'extract'):
            out[n] = max(enc) + 1
        elif op == 'cheb':
            out[n] = enc[0] + cheb_depth(len(attr[0]) - 1)
        else:
            out[n] = max(enc)
    return out


def lower_bound(degree: int, integer_top: bool) -> int:
    """Smallest depth of a CKKS circuit computing a polynomial of this degree."""
    d = degree + (0 if integer_top else 1)
    return math.ceil(math.log2(d)) if d > 1 else 0


def certify(G, roots) -> Dict[str, int]:
    """degree (max over the roots), bound (the depth any circuit computing the
    rule needs) and depth (of this circuit, through refreshes)."""
    deg = degrees(G, roots)
    tot = total_depths(G, roots)
    bound = max(lower_bound(*deg[r]) for r in roots)
    return dict(degree=max(deg[r][0] for r in roots), bound=bound, depth=max(tot[r] for r in roots))
