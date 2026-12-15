"""Comparisons on encrypted values: |x| and sign(x) as polynomials.

The DSL records `abs` and `sign` nodes (see dsl.absolute, sign, minimum,
maximum, clip). Before optimisation, `lower` replaces each one by a polynomial
circuit valid on the node's domain [-M, M] (declared, or derived from
value_bound), in one of two ways:

  composite  sign(x) by a composition of odd polynomials, |x| = x * sign(x):
             the shallowest of the minimax composites of sign_tables.py (Lee,
             Lee, Kim, No, IEEE TDSC 2021: each step the odd minimax
             approximation of 1 on the previous step's image; degrees 7 and 15)
             and of j steps of g_3 then 2 of f_3 (Cheon, Kim, Kim, ASIACRYPT
             2020). The error falls geometrically with depth: |x| to 7.8e-4 * M
             at depth 12 and 9.2e-5 * M at depth 16 (6e-4 and 1.4e-4 at depths
             16 and 19 with g_3 / f_3).
  cheb       |x| by one Chebyshev interpolant of degree d: error ~0.55 M / d,
             depth log2(d) + 2. Cheaper in depth, dearer in products at fine
             precision. Used for |x| only (an interpolant of sign is poor).

Every step's output is wrapped in a `barrier` node (identity, declared range:
the step's output bound, about [-1, 1]): the polynomial passes treat it as a new variable, so each step stays a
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

from . import passes, sign_tables

#: sign(x) counts as exact where |approximation - sign| <= SIGN_TOLERANCE (small
#: enough that a selection by sign weighs a rejected model by at most 1e-6).
SIGN_TOLERANCE = 2.0**-20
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


@functools.lru_cache(maxsize=None)
def _dense_grid():
    """_grid plus evenly spaced points: minimax composites oscillate at their
    bound, so their extrema between log-spaced points matter."""
    return np.unique(np.concatenate([_grid(), np.linspace(-1.0, 1.0, 400001)]))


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


#: Minimax composites are exact on their design interval and fail just beyond
#: it (|x| at 1.0002 M, sign at 1.002 M): they are applied to x / (MARGIN * M),
#: so that, like g3/f3 (wrong from 1.06 M), they hold up to 1.05 M. Their error
#: and gap are measured with this margin.
DOMAIN_MARGIN = 1.05


def _widen(steps, margin=DOMAIN_MARGIN):
    """The composite of steps applied to x / margin."""
    first = np.asarray(steps[0], dtype=float) / margin ** np.arange(len(steps[0]))
    return (tuple(float(v) for v in first),) + tuple(steps[1:])


def _ckk_steps(j):
    return tuple(tuple(float(v) for v in c) for c in [_G3] * j + [_F3] * F_STEPS)


@functools.lru_cache(maxsize=None)
def abs_options() -> Tuple[Tuple[int, float, tuple, str], ...]:
    """Composite sign circuits for |x| = x * s(x) on [-1, 1]: (depth, error,
    steps, name), shallowest first (ties: smallest error)."""
    out = [(3 * (j + F_STEPS) + 1, err, _ckk_steps(j), f"x*g3^{j}f3^{F_STEPS}") for j, err, _ in composite_table()]
    for depth, _, steps in sign_tables.ABS:
        steps = _widen(steps)
        err, _ = _measure(steps)  # (the table's grid is coarser than _grid)
        out.append((depth, err, steps, "x*minimax" + str(tuple(len(c) - 1 for c in steps))))
    return tuple(sorted(out, key=lambda o: (o[0], o[1])))


@functools.lru_cache(maxsize=None)
def _measure(steps):
    """(sup |x * s(x) - |x||, smallest gap where s is within SIGN_TOLERANCE of
    sign, or inf if |s| exceeds 1 + SIGN_TOLERANCE) on [-1, 1]."""
    x = _dense_grid()
    s = x
    for c in steps:
        s = np.polynomial.polynomial.polyval(s, c)
    abs_err = float(np.max(np.abs(x * s - np.abs(x))))
    if np.max(np.abs(s)) > 1 + SIGN_TOLERANCE:
        return abs_err, math.inf
    bad = (np.abs(s - np.sign(x)) > SIGN_TOLERANCE) & (x != 0)
    # 1% above the last bad grid point: the grid's resolution near the gap
    return abs_err, 1.01 * float(np.max(np.abs(x[bad]))) if bad.any() else 0.0


@functools.lru_cache(maxsize=None)
def sign_options() -> Tuple[Tuple[int, float, tuple, str], ...]:
    """Composite sign circuits exact (within SIGN_TOLERANCE) for |x| >= gap on
    [-1, 1]: (depth, gap, steps, name), shallowest first."""
    out = [(3 * (j + F_STEPS), gap, _ckk_steps(j), f"g3^{j}f3^{F_STEPS}") for j, _, gap in composite_table()]
    for depth, _, steps in sign_tables.SIGN:
        steps = _widen(steps)
        _, gap = _measure(steps)
        if math.isfinite(gap):
            out.append((depth, gap, steps, "minimax" + str(tuple(len(c) - 1 for c in steps))))
    return tuple(sorted(out, key=lambda o: (o[0], o[1])))


@functools.lru_cache(maxsize=None)
def step_bounds(steps) -> Tuple[float, ...]:
    """Bound on |output| of each step of a composite, for inputs in [-1, 1]."""
    x = _grid()
    out = []
    for c in steps:
        x = np.polynomial.polynomial.polyval(x, c)
        out.append(float(np.max(np.abs(x))) * (1 + 1e-9))
    return tuple(out)


def choose_abs(method: str, precision: float):
    """Cheapest approximation of |x| on [-1, 1] with error <= precision:
    (param, error, depth, name); param is the composite's steps, or the
    Chebyshev degree."""
    if method == 'composite':
        for depth, err, steps, name in abs_options():
            if err <= precision:
                return steps, err, depth, name
    else:
        from .ir import cheb_depth

        for d, err in cheb_table():
            if err <= precision:
                return d, err, cheb_depth(d), f"Chebyshev degree {d}"
    return None


def choose_sign(gap: float):
    """Shallowest composite sign that is exact (within SIGN_TOLERANCE) for
    |x| >= gap on [-1, 1]: (steps, gap reached, depth, name)."""
    for depth, g, steps, name in sign_options():
        if g <= gap:
            return steps, g, depth, name
    return None


def finest():
    """(finest |x| error, smallest sign gap) of the composites."""
    return min(o[1] for o in abs_options()), min(o[1] for o in sign_options())


# ------------------------------------------------------------------ lowering
#: Domains [-M, M] with M in this range are normalised by the first step's
#: coefficients (c_k / M^k); wider or narrower ones by one product with 1/M
#: first, which keeps every step's polynomial on [-1, 1], where the power basis
#: is stable (M^7 beyond 2^20 forced Chebyshev series, one level more per step).
INLINE_NORMALISATION = (0.5, 2.0)


def _sign_circuit(G, x, M: float, steps, out_scale: float = 1.0):
    """out_scale * sign(x / M), x in [-M, M], as the composite of `steps` (odd
    polynomials on [-1, 1], see choose_sign / choose_abs). Every step's input
    is a barrier: the steps are not composed, and a refresh
    (passes.place_refresh) goes on the one input of a step."""
    bounds = step_bounds(tuple(steps))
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
            y = G.barrier(y, -bounds[i], bounds[i])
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
                steps, gap, depth, name = pick
                depth += not INLINE_NORMALISATION[0] <= M <= INLINE_NORMALISATION[1]
                _declare(G, x, M)
                r = _sign_circuit(G, x, M, steps, scale)
                notes.append(
                    f"sign on [-{M:.3g}, {M:.3g}] by {name} (depth {depth}): exact for " f"|x| >= {gap * M:.1e}"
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
                p, err, depth, name = pick
                if use == 'composite':
                    depth += not INLINE_NORMALISATION[0] <= M <= INLINE_NORMALISATION[1]
                _declare(G, x, M)
                if use == 'composite':
                    r = G.mul(x, _sign_circuit(G, x, M, p, scale))
                else:
                    c = _cheb_abs(p, M) * scale
                    r = G.cheb(x, c, -M, M)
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
