"""Comparisons on encrypted values: |x| and sign(x) as polynomials.

The DSL records `abs` and `sign` nodes (see dsl.absolute, sign, minimum,
maximum, clip). Before optimisation, `lower` replaces each one by a polynomial
circuit valid on the node's domain [-M, M] (declared, or derived from
value_bound), in one of two ways:

  composite  sign(x) by j steps of g_3 and 2 of f_3 (odd polynomials of degree 7,
             Cheon, Kim, Kim, ASIACRYPT 2020), |x| = x * sign(x). The error falls
             geometrically with depth (3 levels per step): |x| to 6e-4 * M at
             depth 16, 1.4e-4 * M at depth 19.
  cheb       |x| by one Chebyshev interpolant of degree d: error ~0.55 M / d,
             depth log2(d) + 2. Cheaper in depth, dearer in products at fine
             precision. Used for |x| only (an interpolant of sign is poor).

Every step's output is wrapped in a `barrier` node (identity, declared range
[-1, 1]): the polynomial passes treat it as a new variable, so each step stays a
degree-7 polynomial (and is still re-synthesised, folded, or evaluated as a
Chebyshev series when cheaper) instead of composing into one polynomial of
degree 7^k. Odd steps keep zero slots at zero, and the Chebyshev |x| is shifted
to vanish at 0, so abs() and sign() preserve the zero padding of model vectors.

Outside its domain a comparison is wrong (the composite sign flips at 1.1 M and
diverges at 1.2 M): the domain is a promise about the inputs.
"""

import functools
import math
from math import comb
from typing import Any, Dict, List, Tuple

import numpy as np

from . import passes

#: sign(x) counts as exact where |approximation - sign| <= SIGN_TOLERANCE.
SIGN_TOLERANCE = 2.0**-10
MAX_G_STEPS = 10
F_STEPS = 2
CHEB_DEGREES = tuple(2**m for m in range(3, 13))  # 8 .. 4096
METHODS = ('composite', 'cheb')

# Cheon, Kim, Kim (ASIACRYPT 2020): g_3 has coefficients over 2^10
_G3 = np.array([0, 4589, 0, -16577, 0, 25614, 0, -12860], dtype=float) / 1024


def _f(n):
    """f_n(x) = sum_i 4^-i C(2i, i) x (1 - x^2)^i (odd, degree 2n+1)."""
    p = np.polynomial.Polynomial([0.0])
    x = np.polynomial.Polynomial([0.0, 1.0])
    one_minus = np.polynomial.Polynomial([1.0, 0.0, -1.0])
    for i in range(n + 1):
        p = p + comb(2 * i, i) / 4**i * x * one_minus**i
    return p.coef


_F3 = _f(3)


def _grid():
    t = np.logspace(-9, 0, 30001)
    return np.concatenate([-t[::-1], [0.0], t])


def _composite(x, j, k=F_STEPS):
    for _ in range(j):
        x = np.polynomial.polynomial.polyval(x, _G3)
    for _ in range(k):
        x = np.polynomial.polynomial.polyval(x, _F3)
    return x


@functools.lru_cache(maxsize=None)
def composite_table() -> Tuple[Tuple[int, float, float], ...]:
    """(g steps, sup |x * s(x) - |x|| on [-1, 1], smallest gap where s is within SIGN_TOLERANCE)."""
    x = _grid()
    rows = []
    for j in range(MAX_G_STEPS + 1):
        s = _composite(x, j)
        abs_err = float(np.max(np.abs(x * s - np.abs(x))))
        bad = (np.abs(s - np.sign(x)) > SIGN_TOLERANCE) & (x != 0)
        gap = float(np.max(np.abs(x[bad]))) if bad.any() else 0.0
        rows.append((j, abs_err, gap))
    return tuple(rows)


@functools.lru_cache(maxsize=None)
def cheb_table() -> Tuple[Tuple[int, float], ...]:
    """(degree, sup error on [-1, 1] of the Chebyshev interpolant of |x| shifted to vanish at 0)."""
    x = _grid()
    out = []
    for d in CHEB_DEGREES:
        c = _cheb_abs(d)
        out.append((d, float(np.max(np.abs(np.polynomial.chebyshev.chebval(x, c) - np.abs(x))))))
    return tuple(out)


def _cheb_abs(d, M=1.0):
    """Chebyshev coefficients on [-M, M] of the degree-d interpolant of |x|, minus
    its value at 0: |0| stays exactly 0, so zero padding survives."""
    c = np.polynomial.chebyshev.Chebyshev.interpolate(np.abs, d, domain=[-M, M]).coef.copy()
    c[0] -= np.polynomial.chebyshev.chebval(0.0, c)
    return c


def choose_abs(method: str, precision: float):
    """Cheapest approximation of |x| on [-1, 1] with error <= precision: (param, error, depth)."""
    if method == 'composite':
        for j, err, _ in composite_table():
            if err <= precision:
                return j, err, 3 * (j + F_STEPS) + 1
    else:
        from .ir import cheb_depth

        for d, err in cheb_table():
            if err <= precision:
                return d, err, cheb_depth(d)
    return None


def choose_sign(gap: float):
    """Fewest g steps such that the composite sign is exact (within SIGN_TOLERANCE)
    for |x| >= gap on [-1, 1]: (j, gap reached, depth)."""
    for j, _, g in composite_table():
        if g <= gap:
            return j, g, 3 * (j + F_STEPS)
    return None


def finest():
    return composite_table()[-1][1], composite_table()[-1][2]


# ------------------------------------------------------------------ lowering
#: Domains [-M, M] with M in this range are normalised by the first step's
#: coefficients (c_k / M^k); wider or narrower ones by one product with 1/M
#: first, which keeps every step's polynomial on [-1, 1], where the power basis
#: is stable (M^7 beyond 2^20 forced Chebyshev series, one level more per step).
INLINE_NORMALISATION = (0.5, 2.0)


def _sign_circuit(G, x, M: float, j: int, out_scale: float = 1.0):
    """out_scale * sign(x / M), x in [-M, M], as j g-steps and F_STEPS f-steps.
    Every step's input is a barrier: the steps are not composed, and a refresh
    (passes.place_refresh) goes on the one input of a step."""
    steps = [_G3] * j + [_F3] * F_STEPS
    inline = INLINE_NORMALISATION[0] <= M <= INLINE_NORMALISATION[1]
    y = G.barrier(x, -M, M) if inline else G.barrier(G.mul(x, G.const(1.0 / M)), -1.0, 1.0)
    for i, c in enumerate(steps):
        c = np.array(c, dtype=float)
        if i == 0 and inline:
            c = c / M ** np.arange(len(c))  # the normalisation rides on the coefficients
        last = i == len(steps) - 1
        if last:
            c = c * out_scale
        y = passes.evaluate(G, y, c, 'estrin')
        if not last:
            y = G.barrier(y, -1.0, 1.0)
    return y


def _declare(G, x, M):
    old = G.domains.get(x)
    G.domains[x] = (max(-M, old[0]), min(M, old[1])) if old else (-M, M)


def lower(G, roots, method: str, ranges: Dict[int, Tuple[float, float]]):
    """Replace the abs/sign nodes reachable from `roots`.

    ranges: value range of every node of the traced graph (domains of nodes
    without a declared one). Returns (new roots, notes)."""
    notes: List[str] = []
    memo: Dict[Any, Any] = {}

    def go(n):
        if n in memo:
            return memo[n]
        op, args, attr = G.nodes[n]
        if op in ('abs', 'sign'):
            from .dsl import CompilationError

            x = go(args[0])
            lo, hi, precision, scale = attr
            if lo is None:
                lo, hi = ranges[args[0]]
            M = max(abs(lo), abs(hi))
            if not math.isfinite(M):
                raise CompilationError(
                    f"The values compared by {'a comparison' if op == 'abs' else 'sign'} "
                    f"have no finite bound: give domain=(lo, hi)."
                )
            if M == 0.0:
                r = G.const(0.0)
            elif op == 'sign':
                pick = choose_sign(precision)
                if pick is None:
                    raise CompilationError(
                        f"sign: precision {precision:g} is finer than the finest supported "
                        f"({finest()[1]:.1e} of the domain)."
                    )
                j, gap, depth = pick
                depth += not INLINE_NORMALISATION[0] <= M <= INLINE_NORMALISATION[1]
                _declare(G, x, M)
                r = _sign_circuit(G, x, M, j, scale)
                notes.append(
                    f"sign on [-{M:.3g}, {M:.3g}] by g3^{j} f3^{F_STEPS} (depth {depth}): exact for "
                    f"|x| >= {gap * M:.1e}"
                )
            else:
                use = method
                pick = choose_abs(use, precision)
                if pick is None and use == 'cheb':
                    use, pick = 'composite', choose_abs('composite', precision)
                if pick is None:
                    raise CompilationError(
                        f"absolute value: precision {precision:g} is finer than the finest "
                        f"supported ({finest()[0]:.1e} of the domain)."
                    )
                p, err, depth = pick
                if use == 'composite':
                    depth += not INLINE_NORMALISATION[0] <= M <= INLINE_NORMALISATION[1]
                _declare(G, x, M)
                if use == 'composite':
                    r = G.mul(x, _sign_circuit(G, x, M, p, scale))
                    name = f"x*g3^{p}f3^{F_STEPS}"
                else:
                    c = _cheb_abs(p, M) * scale
                    r = G.cheb(x, c, -M, M)
                    name = f"Chebyshev degree {p}"
                notes.append(
                    f"|x| on [-{M:.3g}, {M:.3g}] by {name} (depth {depth}): max error " f"{abs(scale) * err * M:.1e}"
                )
        elif args:
            r = G.rebuild(op, [go(a) for a in args], attr)
        else:
            r = n
        memo[n] = r
        return r

    return tuple(go(r) for r in roots), notes


def has_comparisons(G, roots) -> bool:
    return any(G.op(n) in ('abs', 'sign') for n in G.topo(roots))
