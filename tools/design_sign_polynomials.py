"""Design the minimax composite sign polynomials of cryptfed/compiler/sign_tables.py.

    python tools/design_sign_polynomials.py > cryptfed/compiler/sign_tables.py

sign(x) on [-1, 1] is approximated by a composition p_K o ... o p_1 of odd
polynomials (Lee, Lee, Kim, No, IEEE TDSC 2021): p_1 is the odd minimax
approximation of 1 on [tau, 1], and each next p_k the odd minimax
approximation of 1 on the image [1 - e, 1 + e] of the previous one, so the
error contracts at every step. Degrees 7 and 15 (3 and 4 levels, Estrin), and
one degree 3 (2 levels) to reach every depth; the power-basis coefficients
stay small (sum |c| <= 2^12), so CKKS evaluates them accurately.

Two tables, by depth: |x| = x * s(x) with the smallest maximum error on
[-1, 1] (tau searched), and sign with the smallest gap tau such that
|s - sign| <= 2^-20 for |x| >= tau. Needs scipy (the library does not).
"""
import functools
import math
import sys

import numpy as np
from scipy.optimize import linprog

LEVELS = {3: 2, 7: 3, 15: 4}
MAX_COEF_SUM = 2.0**12
SIGN_TOLERANCE = 2.0**-20  # as cryptfed.compiler.compare
GRID = np.unique(np.concatenate([np.geomspace(1e-10, 1, 30001), np.linspace(0, 1, 30001)]))


@functools.lru_cache(maxsize=None)
def stage(d, m, M):
    """Odd polynomial of degree d minimising max |p - 1| on [m, M]: (power coefficients, error)."""
    k = (d + 1) // 2
    fine = np.unique(np.concatenate([np.geomspace(m, M, 3000), np.linspace(m, M, 3000)]))
    n = 40 * k
    xs = (m + M) / 2 + (M - m) / 2 * np.cos(np.pi * (np.arange(n) + 0.5) / n)
    for _ in range(8):
        A = np.stack([(xs / M) ** (2 * i + 1) for i in range(k)], 1)
        ones = np.ones((len(xs), 1))
        r = linprog(
            np.r_[np.zeros(k), 1.0],
            A_ub=np.block([[A, -ones], [-A, -ones]]),
            b_ub=np.r_[np.ones(len(xs)), -np.ones(len(xs))],
            bounds=[(None, None)] * k + [(0, None)],
            method='highs',
        )
        c, t = r.x[:k], r.x[-1]
        err = np.abs(sum(c[i] * (fine / M) ** (2 * i + 1) for i in range(k)) - 1)
        if err.max() <= t * (1 + 1e-6) + 1e-15:
            break
        xs = np.concatenate([xs, fine[np.argsort(err)[-4 * k:]]])
    coef = np.zeros(d + 1)
    for i in range(k):
        coef[2 * i + 1] = c[i] / M ** (2 * i + 1)
    return tuple(coef), float(err.max())


def composite(tau, degrees, margin=0.0):
    """Steps for inputs in [tau, 1]. Each next step is designed on the previous
    image widened by `margin` (relative): the image of a finite design grid
    can overshoot its interval, where a minimax step's error exceeds its bound."""
    m, M, polys = tau, 1.0, []
    for d in degrees:
        c, e = stage(d, float(f'{m:.15g}'), float(f'{M:.15g}'))
        polys.append(c)
        m, M = 1 - e * (1 + margin), 1 + e * (1 + margin)
        if m <= 0:
            return polys, math.inf  # the step no longer separates the signs
    return polys, e


def apply(polys, x):
    for c in polys:
        x = np.polynomial.polynomial.polyval(x, c)
    return x


def sequences(levels):
    """Degree sequences with these levels: optionally one 3, then 7s, then 15s."""
    out = []
    for three in (0, 1):
        rest = levels - 2 * three
        for b in range(rest // 4 + 1):
            if (rest - 4 * b) % 3 == 0:
                a = (rest - 4 * b) // 3
                out.append((3,) * three + (7,) * a + (15,) * b)
    return out


def valid(polys):
    return all(np.abs(c).sum() <= MAX_COEF_SUM for c in polys)


def best_abs(levels):
    """(error, polys) of the most accurate |x| = x * s(x) with s of these levels."""
    best = None
    for seq in sequences(levels):
        taus = np.geomspace(1e-8, 0.5, 30)
        for rnd in range(2):
            scores = []
            for tau in taus:
                polys, _ = composite(tau, seq)
                s = apply(polys, GRID)
                err = float(np.max(np.abs(GRID * s - GRID)))
                ok = valid(polys) and np.max(np.abs(s)) <= 1 + 2 * err
                scores.append(err if ok else math.inf)
                if ok and (best is None or err < best[0]):
                    best = (err, polys)
            i = int(np.argmin(scores))
            taus = np.geomspace(taus[max(i - 1, 0)], taus[min(i + 1, len(taus) - 1)], 12)
    return best


def measured(polys):
    """(smallest gap where |s - sign| <= SIGN_TOLERANCE, max |s|) on a dense grid."""
    x = np.unique(np.concatenate([GRID, np.logspace(-9, 0, 30001)]))
    s = apply(polys, x)
    bad = np.abs(s - 1) > SIGN_TOLERANCE
    return (float(np.max(x[bad])) if bad.any() else 0.0), float(np.max(np.abs(s)))


def best_sign(levels):
    """(gap, polys): smallest tau with |s - sign| <= SIGN_TOLERANCE for |x| >= tau
    (designed for half the tolerance on 5%-widened intervals, then measured)."""
    best = None
    for seq in sequences(levels):
        lo, hi = -10.0, math.log10(0.9)  # log10 tau
        polys, e = composite(10**hi, seq, 0.05)
        if e > SIGN_TOLERANCE / 2 or not valid(polys):
            continue
        for _ in range(30):
            mid = (lo + hi) / 2
            p, e = composite(10**mid, seq, 0.05)
            if e <= SIGN_TOLERANCE / 2 and valid(p):
                hi, polys = mid, p
            else:
                lo = mid
        gap, top = measured(polys)
        if top <= 1 + SIGN_TOLERANCE and (best is None or gap < best[0]):
            best = (gap, polys)
    return best


def fmt(polys):
    return '(' + ', '.join('(' + ', '.join(repr(float(v)) for v in c) + ',)' for c in polys) + ',)'


def main(which=('abs', 'sign')):
    print('"""Minimax composite sign polynomials (generated by tools/design_sign_polynomials.py).')
    print()
    print('ABS: (depth of |x| = x * s(x), max error on [-1, 1], power coefficients of each step).')
    print('SIGN: (depth of s, gap tau: |s - sign| <= 2^-10 for |x| >= tau, coefficients).')
    print('"""')
    print()
    print('ABS = (')
    for levels in range(4, 29) if 'abs' in which else ():
        r = best_abs(levels)
        if r is not None:
            print(f'    ({levels + 1}, {r[0]!r}, {fmt(r[1])}),', flush=True)
            print(f'abs depth {levels + 1}: {r[0]:.2e}', file=sys.stderr, flush=True)
    print(')')
    print()
    print('SIGN = (')
    for levels in range(4, 29) if 'sign' in which else ():
        r = best_sign(levels)
        if r is not None:
            print(f'    ({levels}, {r[0]!r}, {fmt(r[1])}),', flush=True)
            print(f'sign depth {levels}: gap {r[0]:.2e}', file=sys.stderr, flush=True)
    print(')')


if __name__ == '__main__':
    main(tuple(sys.argv[1:]) or ('abs', 'sign'))
