"""Optimisation passes. Each takes a graph and a tuple of roots, returns new roots.

fold       scalar fusion: plaintext constants are hoisted out of products, merged,
           and re-attached (through sums and slot sums when it helps) to the operand
           where they cost the least depth. Exact dynamic program over the DAG.
balance    tree-height reduction: every product chain is flattened, repeated factors
           become binary powers built from shared squares, and the factors are
           multiplied Huffman-style, shallowest first (depth-optimal per chain).
polysynth  polynomial re-synthesis: a maximal subgraph that is a polynomial in a
           single encrypted node is collapsed to its coefficients and re-emitted
           with a chosen evaluator (Horner, Estrin, Paterson-Stockmeyer, or OpenFHE's
           Chebyshev series when the input range is known).

These are the passes that worked in the comparison of optimisers on a trust-weighted
FedAvg rule (depth 12 -> 5); generic rewriting searches and e-graphs were slower and
reached worse graphs, so they are not included.
"""

import heapq
import math
from typing import Any, Dict

import numpy as np
from numpy.polynomial import polynomial as npp


def _roots(roots):
    return roots if isinstance(roots, tuple) else (roots,)


def leaf_scale(G, n, c):
    if c == 1.0:
        return n
    if c == -1.0:
        return G.neg(n)
    return G.mul(G.const(c), n)


def huffman_product(G, items, coef=1.0):
    """Product of encrypted items times a constant, at minimum depth."""
    items = list(items)
    if not items:
        return G.const(coef)
    negative = coef < 0
    c = abs(coef)
    if c != 1.0:
        j = min(range(len(items)), key=lambda i: (G.depth(items[i]), items[i]))
        items[j] = G.mul(G.const(c), items[j])
    heap = [(G.depth(x), x) for x in items]
    heapq.heapify(heap)
    while len(heap) > 1:
        _, a = heapq.heappop(heap)
        _, b = heapq.heappop(heap)
        m = G.mul(a, b)
        heapq.heappush(heap, (G.depth(m), m))
    out = heap[0][1]
    return G.neg(out) if negative else out


class Powers:
    """x^(2^j) by repeated squaring (shared), x^m as a Huffman product of its bits."""

    def __init__(self, G, x):
        self.G, self.sq = G, [x]

    def square(self, j):
        while len(self.sq) <= j:
            self.sq.append(self.G.mul(self.sq[-1], self.sq[-1]))
        return self.sq[j]

    def bits(self, m):
        return [self.square(j) for j in range(m.bit_length()) if (m >> j) & 1]

    def pow(self, m, coef=1.0):
        return huffman_product(self.G, self.bits(m), coef)


def _key(G, n, chunks=8):
    """Ranking of alternative subgraphs: depth, then ciphertext products, then
    constant products. The products are counted over the subgraph as a tree
    (a shared subexpression counts once per use), memoised per node: exact
    counts need a traversal per candidate, quadratic on graphs with thousands
    of nodes (order statistics), and the ranking rarely differs."""
    memo = G.__dict__.setdefault('_tree_counts', {})

    def tc(m):
        r = memo.get(m)
        if r is None:
            stack = [m]
            while stack:  # iterative: graphs can be deep
                x = stack[-1]
                pend = [a for a in G.args(x) if G.enc(a) and a not in memo]
                if pend:
                    stack.extend(pend)
                    continue
                stack.pop()
                if x in memo:
                    continue
                op, args = G.op(x), G.args(x)
                cc = cp = 0
                for a in args:
                    if G.enc(a):
                        cc += memo[a][0]
                        cp += memo[a][1]
                k = chunks if G.shape(x) == 'vec' else 1
                if op == 'mul' and G.enc(x):
                    a, b = args
                    if G.enc(a) and G.enc(b):
                        cc += k
                    elif abs(G.cval(a if G.is_const(a) else b)) != 1.0:
                        cp += k
                memo[x] = (cc, cp)
            r = memo[m]
        return r

    if not G.enc(n):
        return (0, 0, 0)
    c = tc(n)
    return (G.depth(n), c[0], c[1])


# ------------------------------------------------------------------ sums
def balance_sums(G, roots):
    """Rebuild every chain of additions as a balanced tree.

    A rule summing over n clients (Python's sum(), or `acc = acc + ...` in a
    loop) traces to a chain n additions long. Additions cost no depth, but the
    other passes walk the graph recursively, so the chain is rebuilt with height
    log2(n). Iterative; terms keep their order.
    """
    users = G.users(roots)
    new, terms = {}, {}
    for n in G.topo(roots):
        op, args, attr = G.nodes[n]
        if op == 'add':
            ts = []
            for a in args:
                if G.op(a) == 'add' and len(users.get(a, ())) == 1 and a in terms:
                    ts.extend(terms.pop(a))  # an inner link of the chain: absorbed
                else:
                    ts.append(new[a])
            terms[n] = ts
            level = ts
            while len(level) > 1:
                level = [
                    G.add(level[i], level[i + 1]) if i + 1 < len(level) else level[i] for i in range(0, len(level), 2)
                ]
            new[n] = level[0]
        elif args:
            new[n] = G.rebuild(op, [new[a] for a in args], attr)
        else:
            new[n] = n
    # Rebuilt nodes keep the ranges declared on the originals (with poly/approx):
    # a rule approximating a function of a sum over 4+ clients (e.g. a distance
    # to the mean) lost them, and with them its exact bounds and Chebyshev
    # evaluation.
    for old, rng in list(G.domains.items()):
        nn = new.get(old)
        if nn is not None and nn != old and nn not in G.domains:
            G.domains[nn] = rng
    return tuple(new[r] for r in _roots(roots))


# ------------------------------------------------------------------ fold
def fold(G, roots):
    memo = {}

    def best(cands):
        return min(cands, key=lambda n: _key(G, n))

    def emit(n, c):
        key = (n, c)
        if key in memo:
            return memo[key]
        if not G.enc(n):
            r = G.const(c * G.cval(n))
            memo[key] = r
            return r
        op, args, attr = G.nodes[n]
        if op == 'neg':
            r = emit(args[0], -c)
        elif op == 'mul' and (G.is_const(args[0]) or G.is_const(args[1])):
            k, x = (args[0], args[1]) if G.is_const(args[0]) else (args[1], args[0])
            r = emit(x, c * G.cval(k))
        elif op == 'mul':
            a, b = args
            cands = [G.mul(emit(a, c), emit(b, 1.0))]
            if c != 1.0:
                cands.append(G.mul(emit(a, 1.0), emit(b, c)))
                cands.append(leaf_scale(G, G.mul(emit(a, 1.0), emit(b, 1.0)), c))
            r = best(cands)
        elif op == 'add':
            a, b = args
            cands = [G.add(emit(a, c), emit(b, c))]
            if c != 1.0:
                cands.append(leaf_scale(G, G.add(emit(a, 1.0), emit(b, 1.0)), c))
            r = best(cands)
        elif op == 'sumslots':
            cands = [leaf_scale(G, G.sumslots(emit(args[0], 1.0)), c)]
            if c != 1.0:
                cands.append(G.sumslots(emit(args[0], c)))
            r = best(cands)
        elif op == 'cheb':
            # A constant factor goes into the series coefficients, for free.
            coeffs, lo, hi = attr
            r = G.cheb(emit(args[0], 1.0), [c * v for v in coeffs], lo, hi)
        elif op == 'barrier':
            # the constant stays outside: the barrier's range is declared for its own value
            r = leaf_scale(G, G.barrier(emit(args[0], 1.0), *attr), c)
        elif op == 'extract':
            # (the constant stays outside: one extraction per slot, whatever
            # constants its users apply)
            r = leaf_scale(G, G.extract(emit(args[0], 1.0), attr[0]), c)
        elif op == 'pack':
            r = leaf_scale(G, G.pack([emit(a, 1.0) for a in args], *attr), c)
        else:
            r = leaf_scale(G, n, c)
        memo[key] = r
        return r

    return tuple(emit(r, 1.0) for r in _roots(roots))


# ------------------------------------------------------------------ balance
def balance(G, roots):
    memo = {}

    def flatten(n, factors, coef):
        op, args, _ = G.nodes[n]
        if not G.enc(n):
            return coef * G.cval(n)
        if op == 'mul':
            for a in args:
                coef = flatten(a, factors, coef)
            return coef
        if op == 'neg':
            return -flatten(args[0], factors, coef)
        factors.append(go(n))
        return coef

    def go(n):
        if n in memo:
            return memo[n]
        op, args, attr = G.nodes[n]
        if op == 'mul' and G.enc(n):
            factors, coef = [], 1.0
            for a in args:
                coef = flatten(a, factors, coef)
            mult = {}
            for f in factors:
                mult[f] = mult.get(f, 0) + 1
            items = []
            for f, m in mult.items():
                items.extend(Powers(G, f).bits(m))
            r = huffman_product(G, items, coef)
        elif args:
            r = G.rebuild(op, [go(a) for a in args], attr)
        else:
            r = n
        memo[n] = r
        return r

    return tuple(go(r) for r in _roots(roots))


# ------------------------------------------------------------------ polynomials
def poly_reps(G, roots):
    """rep[n] = (base, coeffs): n is the polynomial `coeffs` of the encrypted node `base`."""
    rep = {}
    for n in G.topo(roots):
        op, args, _ = G.nodes[n]
        if not G.enc(n):
            rep[n] = (None, np.array([G.cval(n)]))
            continue
        r = None
        if op in ('add', 'mul', 'neg'):
            bases = {rep[a][0] for a in args} - {None}
            if len(bases) == 1:
                b = bases.pop()
                cs = [rep[a][1] for a in args]
                if op == 'add':
                    r = (b, npp.polyadd(*cs))
                elif op == 'mul':
                    r = (b, npp.polymul(*cs))
                else:
                    r = (b, -cs[0])
        rep[n] = r if r is not None else (n, np.array([0.0, 1.0]))
    return rep


def base_domains(G, roots):
    """Value ranges of polynomial bases, from the ranges declared with approx()/poly().

    A declared range on x carries over to the base b when x is affine in b
    (x = a1*b + a0), as for approx(f, kappa * norm_sq(delta), domain=...)."""
    rep = poly_reps(G, roots)
    out = {}
    for x, (lo, hi) in G.domains.items():
        if x not in rep:
            continue
        b, cs = rep[x]
        cs = np.trim_zeros(np.asarray(cs, dtype=float), 'b')
        if b == x:
            out[b] = (lo, hi)
        elif len(cs) == 2 and cs[1] != 0.0:
            a0, a1 = (cs[0], cs[1])
            out[b] = tuple(sorted(((lo - a0) / a1, (hi - a0) / a1)))
    return out


def base_tolerances(G, roots):
    """Errors approx() already accepts on the polynomial of each base (relative
    to the approximated function's scale), keyed like base_domains."""
    rep = poly_reps(G, roots)
    out = {}
    for x, tol in G.tolerances.items():
        if x in rep and x in G.domains:
            b = rep[x][0]
            out[b] = min(tol, out.get(b, tol))
    return out


#: Polynomials above this degree are left as written: re-synthesising them would
#: build graphs as large as the degree (12 nested squarings have degree 4096).
MAX_SYNTH_DEGREE = 64


def polysynth(G, roots, method, domains=None, min_degree=3):
    """Re-emit every maximal polynomial of degree >= min_degree with `method`.

    Returns (roots, info) where info lists the re-synthesised polynomials. A
    polynomial whose base has no known range falls back from 'cheb' to Horner
    above degree 15 and to Paterson-Stockmeyer below.
    """
    rep = poly_reps(G, roots)
    domains = domains or {}
    memo, info = {}, []

    def go(n):
        if n in memo:
            return memo[n]
        op, args, attr = G.nodes[n]
        base, coeffs = rep[n]
        coeffs = np.trim_zeros(np.asarray(coeffs, dtype=float), 'b')
        if base is not None and base != n and min_degree <= len(coeffs) - 1 <= MAX_SYNTH_DEGREE:
            x = go(base)
            m = method
            if m == 'cheb' and base not in domains:
                m = 'horner' if len(coeffs) - 1 > 15 else 'ps'
            info.append(dict(degree=len(coeffs) - 1, method=m))
            r = evaluate(G, x, coeffs, m, domains.get(base))
        elif args:
            r = G.rebuild(op, [go(a) for a in args], attr)
        else:
            r = n
        memo[n] = r
        return r

    return tuple(go(r) for r in _roots(roots)), info


def centre(domain):
    """Shift c that power-basis evaluators subtract from a variable on `domain`
    (its midpoint), or 0.0 when the domain is unknown or already centred."""
    if domain is None:
        return 0.0
    lo, hi = domain
    return (lo + hi) / 2 if abs(lo + hi) > 1e-12 * (hi - lo) else 0.0


def evaluate(G, x, a, method, domain=None):
    """Emit sum_k a[k] x^k with the given evaluator.

    With a known domain, the power-basis evaluators (Horner, Estrin,
    Paterson-Stockmeyer) run on t = x - c, c the domain's midpoint: CKKS
    rounding grows as |t|^degree (see program.MAX_POWER_MAGNITUDE), and
    centring divides it by up to 2^degree for one free constant addition."""
    a = [float(v) for v in a]
    c = centre(domain) if method in ('horner', 'estrin', 'ps') else 0.0
    if c:
        # p(x) = q(x - c), with q(t) = p(t + c)
        a = [float(v) for v in npp.Polynomial(a)(npp.Polynomial([c, 1.0])).coef]
        x = G.add(x, G.const(-c))
    n = len(a) - 1
    P = Powers(G, x)
    if method == 'horner':
        acc = G.const(a[n])
        for k in range(n - 1, -1, -1):
            acc = G.add(G.mul(acc, x), G.const(a[k]))
        return acc
    if method == 'estrin':
        level = [
            G.add(G.const(a[i]), G.mul(G.const(a[i + 1]), x)) if i + 1 <= n else G.const(a[i])
            for i in range(0, n + 1, 2)
        ]
        j = 1
        while len(level) > 1:
            xp = P.square(j)
            level = [
                G.add(level[i], G.mul(level[i + 1], xp)) if i + 1 < len(level) else level[i]
                for i in range(0, len(level), 2)
            ]
            j += 1
        return level[0]
    if method == 'ps':
        k = 1 << math.ceil(math.log2(math.sqrt(n + 1)))

        def rec(c):
            d = len(c) - 1
            if d < k:
                return G.sum_list([G.const(c[0])] + [P.pow(j, c[j]) for j in range(1, d + 1) if c[j] != 0.0])
            m = k
            while 2 * m <= d:
                m *= 2
            giant = P.square(int(math.log2(m)))
            return G.add(G.mul(rec(c[m:]), giant), rec(c[:m]))

        return rec(a)
    if method == 'cheb':
        lo, hi = domain
        ch = np.polynomial.Polynomial(a).convert(kind=np.polynomial.Chebyshev, domain=[lo, hi])
        return G.cheb(x, ch.coef, lo, hi)
    raise ValueError(f"Unknown polynomial evaluator '{method}'.")


#: Products by an integer up to this size are computed with additions
#: (double and add): a product by a plaintext constant costs a CKKS level, an
#: addition none. The rounding error grows by |k| either way.
MAX_ADDITION_INTEGER = 64


def _times_integer(G, x, k):
    """k * x with additions (k a positive integer)."""
    acc, power = None, x
    while True:
        if k & 1:
            acc = power if acc is None else G.add(acc, power)
        k >>= 1
        if not k:
            return acc
        power = G.add(power, power)


def integer_products(G, roots):
    """Replace every product of a ciphertext by an integer 2 <= |k| <=
    MAX_ADDITION_INTEGER (q * f in q-FFL, 2 * x * y in a square) with additions,
    which consume no level."""
    memo = {}
    for n in G.topo(_roots(roots)):
        op, args, attr = G.nodes[n]
        new = [memo.get(a, a) for a in args]
        if op == 'mul' and G.enc(n) and (G.is_const(new[0]) or G.is_const(new[1])):
            c, x = (new[0], new[1]) if G.is_const(new[0]) else (new[1], new[0])
            k = G.cval(c)
            if float(k).is_integer() and 2 <= abs(k) <= MAX_ADDITION_INTEGER:
                y = _times_integer(G, x, int(abs(k)))
                memo[n] = G.neg(y) if k < 0 else y
                continue
        memo[n] = n if new == list(args) else G.rebuild(op, new, attr)
    return tuple(memo[r] for r in _roots(roots))


# ------------------------------------------------------------------ refresh placement
#: Levels a ciphertext must still have for an interactive refresh (OpenFHE's
#: IntMPBoot under FLEXIBLEAUTO rescaling: 3 for IntMPBootAdjustScale, plus the
#: pending rescale; measured with OpenFHE 1.5.1, 4 works and 3 fails).
REFRESH_SPARE_LEVELS = 4


def place_refresh(G, roots, context_depth: int):
    """Insert refresh nodes so that `roots` run in a context of `context_depth`
    levels: every refreshed value has at least REFRESH_SPARE_LEVELS levels left,
    and no node is deeper than context_depth. Returns the new roots, or None if
    some single operation needs more levels than a refresh leaves.

    Greedy and as late as possible: a value is refreshed only when an operation
    that uses it would otherwise go deeper than the refresh budget
    B = context_depth - REFRESH_SPARE_LEVELS and the levels still to come after
    that operation would not fit in the context. A value deeper than B is then
    never needed by anything that does not fit, since its own tail fitted. Hash-consing shares a refresh
    among all the users of a value, so each value is refreshed at most once."""
    budget = context_depth - REFRESH_SPARE_LEVELS
    if budget < 1:
        return None
    order = G.topo(roots)
    users = G.users(roots)

    def levels_of(n):
        """Levels operation n adds on top of its deepest encrypted operand."""
        ins = [G.depth(a) for a in G.args(n) if G.enc(a)]
        return G.depth(n) - max(ins) if ins else 0

    # longest chain of levels from (after) n to an output, and to the next
    # barrier (the end of a polynomial step, see compare.py)
    tail: Dict[int, Any] = {}
    stage: Dict[int, Any] = {}
    for n in reversed(order):
        tail[n] = max((tail[u] + levels_of(u) for u in users.get(n, ())), default=0)
        stage[n] = max((levels_of(u) + (0 if G.op(u) == 'barrier' else stage[u]) for u in users.get(n, ())), default=0)

    new = {}
    for n in order:
        op, args, attr = G.nodes[n]
        if not args:
            new[n] = n
            continue
        m = G.rebuild(op, [new[a] for a in args], attr)
        if (
            op == 'barrier'
            and G.enc(m)
            and 0 < G.depth(m) <= budget
            and G.depth(m) + stage[n] > budget
            and G.depth(m) + tail[n] > context_depth
            and stage[n] <= budget
        ):
            # A polynomial step starts here and would not fit: refresh its one
            # input, rather than the several powers of it the step computes.
            m = G.refresh(m)
        elif G.enc(m) and G.depth(m) > budget and G.depth(m) + tail[n] > context_depth:
            margs = G.args(m)
            step = levels_of(m)
            if step > budget:
                return None
            fixed = [
                G.refresh(a) if (G.enc(a) and G.depth(a) <= budget and G.depth(a) + step > budget) else a for a in margs
            ]
            m = G.rebuild(G.op(m), fixed, G.attr(m))
            # (the levels after m may still exceed the context: later
            # operations refresh again)
        new[n] = m
    out = tuple(new[r] for r in roots)
    if max(G.depth(r) for r in out) > context_depth:
        return None
    return out
