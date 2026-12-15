"""Hash-consed expression DAG for homomorphic aggregation rules.

Every node is immutable and identified by an integer id, so structurally equal
subexpressions are shared (common-subexpression elimination is built in) and any
property of a node (shape, encryption, depth) is memoised on its id.

Node kinds
    var      (name, shape, enc)   leaf: a client model, the global model, a client metric
    const    value                plaintext scalar known to the server
    add      (a, b)
    neg      (a,)                 free in CKKS (EvalNegate)
    mul      (a, b)               ct*ct consumes a level, so does ct*const unless const = +-1
    sumslots (a,)                 sum of all entries of a vector -> scalar (rotate-and-sum)
    cheb     (a,) + coeffs        OpenFHE Chebyshev series on [lo, hi]
    barrier  (a,) + (lo, hi)      identity whose value lies in [lo, hi]; the polynomial
                                  passes treat it as a new variable (see compare.py)
    abs      (a,) + (lo, hi, precision, scale)   scale * |a|, before lowering
    sign     (a,) + (lo, hi, precision, scale)   scale * sign(a), before lowering
                                  (compare.lower replaces both by polynomials)
    refresh  (a,)                 the same value at depth 0: one interactive round with the
                                  key holders (threshold CKKS), placed by passes.place_refresh
    pack     (a_0, .., a_m-1) + (pad,)   scalars -> one ciphertext with a_g in slot g and pad
                                  in the other slots (a product by one-hot masks: one level)
    extract  (p,) + (g,)          slot g of a packed value, in every slot (mask, slot sum)
    netout   (x_0, .., x_n-1) + (rank, lo, hi, precision)   the rank-th smallest of the
                                  scalars x, before order.lower_networks builds the network

Shapes: 'vec' is model-sized and split into ciphertext chunks when executed;
'scal' is one ciphertext holding the same value in every slot; 'pack' is one
ciphertext holding one value per slot (per client, say). Element-wise
operations work on all three; a scalar combined with a packed value applies
to every slot.


Depth follows CKKS with FLEXIBLEAUTO rescaling: every multiplication by a
ciphertext or by a plaintext constant other than +-1 consumes one level.
"""

import math
from typing import Dict, Tuple

import numpy as np


def cheb_depth(degree: int) -> int:
    """Levels consumed by OpenFHE's EvalChebyshevSeries (measured: 7 -> 5, 15 -> 6, 31 -> 7)."""
    return math.ceil(math.log2(degree + 1)) + 2


class Graph:
    """Hash-consed DAG of FHE operations: identical nodes are created once.

    A node is (op, args, attr), identified by its index. The graph tracks,
    per node, its shape (vector or scalar), whether it is encrypted, its
    multiplicative depth and declared value ranges, which the passes use to
    rewrite it and the cost model to price it.
    """

    def __init__(self):
        self.nodes = []  # id -> (op, args, attr)
        self.index = {}
        self.domains: Dict[int, Tuple[float, float]] = {}  # declared value ranges
        # approx(): error of the interpolant relative to the function's scale,
        # keyed like domains by the approximated node
        self.tolerances: Dict[int, float] = {}
        self._shape, self._enc, self._depth, self._zp = {}, {}, {}, {}

    # ---------------------------------------------------------------- building
    def mk(self, op, args=(), attr=None):
        key = (op, tuple(args), attr)
        nid = self.index.get(key)
        if nid is None:
            nid = len(self.nodes)
            self.nodes.append(key)
            self.index[key] = nid
            # Analyse the node now, while its children are analysed already: the
            # analyses never recurse, whatever the graph's height (a sum over
            # thousands of clients is a chain thousands of nodes long).
            self.shape(nid), self.enc(nid), self.depth(nid), self.zero_padded(nid)
        return nid

    def op(self, n):
        return self.nodes[n][0]

    def args(self, n):
        return self.nodes[n][1]

    def attr(self, n):
        return self.nodes[n][2]

    def is_const(self, n):
        return self.nodes[n][0] == 'const'

    def cval(self, n):
        return self.nodes[n][2]

    def var(self, name, shape, enc=True):
        return self.mk('var', (), (name, shape, bool(enc)))

    def const(self, v):
        v = float(v)
        return self.mk('const', (), 0.0 if v == 0.0 else v)

    def add(self, a, b):
        if self.is_const(a) and self.is_const(b):
            return self.const(self.cval(a) + self.cval(b))
        if self.is_const(a) and self.cval(a) == 0.0:
            return b
        if self.is_const(b) and self.cval(b) == 0.0:
            return a
        a, b = sorted((a, b))
        return self.mk('add', (a, b))

    def neg(self, a):
        if self.is_const(a):
            return self.const(-self.cval(a))
        if self.op(a) == 'neg':
            return self.args(a)[0]
        return self.mk('neg', (a,))

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def mul(self, a, b):
        if self.is_const(a) and self.is_const(b):
            return self.const(self.cval(a) * self.cval(b))
        if self.is_const(b):
            a, b = b, a
        if self.is_const(a):
            c = self.cval(a)
            if c == 1.0:
                return b
            if c == -1.0:
                return self.neg(b)
            if c == 0.0:
                return self.const(0.0)
        a, b = sorted((a, b))
        return self.mk('mul', (a, b))

    def sumslots(self, a):
        return self.mk('sumslots', (a,))

    def cheb(self, a, coeffs, lo, hi):
        return self.mk('cheb', (a,), (tuple(float(c) for c in coeffs), float(lo), float(hi)))

    def barrier(self, a, lo, hi):
        n = self.mk('barrier', (a,), (float(lo), float(hi)))
        self.domains[n] = (float(lo), float(hi))
        return n

    def pack(self, args, pad=0.0):
        return self.mk('pack', tuple(args), (float(pad),))

    def extract(self, p, g):
        return self.mk('extract', (p,), (int(g),))

    def netout(self, args, rank, lo, hi, precision):
        lo = None if lo is None else float(lo)
        hi = None if hi is None else float(hi)
        return self.mk('netout', tuple(args), (int(rank), lo, hi, float(precision)))

    def refresh(self, a):
        return a if self.op(a) == 'refresh' or not self.enc(a) else self.mk('refresh', (a,))

    def compare(self, op, a, lo, hi, precision, scale=1.0):
        """An abs or sign node (lowered to polynomials by compare.lower)."""
        lo = None if lo is None else float(lo)
        hi = None if hi is None else float(hi)
        return self.mk(op, (a,), (lo, hi, float(precision), float(scale)))

    def rebuild(self, op, args, attr):
        if op == 'add':
            return self.add(*args)
        if op == 'mul':
            return self.mul(*args)
        if op == 'neg':
            return self.neg(args[0])
        if op == 'sumslots':
            return self.sumslots(args[0])
        if op == 'barrier':
            return self.barrier(args[0], *attr)
        if op == 'refresh':
            return self.refresh(args[0])
        return self.mk(op, args, attr)

    def sum_list(self, terms):
        acc = terms[0]
        for t in terms[1:]:
            acc = self.add(acc, t)
        return acc

    # ---------------------------------------------------------------- analysis
    def shape(self, n):
        s = self._shape.get(n)
        if s is None:
            op, args, attr = self.nodes[n]
            if op == 'var':
                s = attr[1]
            elif op in ('const', 'sumslots', 'extract', 'netout'):
                s = 'scal'
            elif op == 'pack':
                s = 'pack'
            else:
                shapes = {self.shape(a) for a in args}
                s = 'vec' if 'vec' in shapes else 'pack' if 'pack' in shapes else 'scal'
            self._shape[n] = s
        return s

    def enc(self, n):
        e = self._enc.get(n)
        if e is None:
            op, args, attr = self.nodes[n]
            if op == 'var':
                e = attr[2]
            elif op == 'const':
                e = False
            else:
                e = any(self.enc(a) for a in args)
            self._enc[n] = e
        return e

    def zero_padded(self, n):
        """For a vector: are the padding slots of its last chunk guaranteed zero?

        Model vectors are zero-padded to whole ciphertexts. Products keep the
        padding at zero, but adding a scalar (or applying a polynomial) fills it,
        which would make a later slot sum count the padding.
        """
        z = self._zp.get(n)
        if z is None:
            op, args, attr = self.nodes[n]
            if self.shape(n) != 'vec':
                z = True
            elif op == 'var':
                z = True
            elif op in ('add',):
                z = all(self.shape(a) == 'vec' and self.zero_padded(a) for a in args)
            elif op in ('neg', 'barrier', 'sign', 'abs', 'refresh'):
                # abs/sign: lowered to circuits that map 0 to 0. refresh: the
                # padding gets noise of ~2^-19 per slot, which a slot sum adds up
                # to ~2^-19 * sqrt(slots): accepted (see place_refresh).
                z = self.zero_padded(args[0])
            elif op == 'mul':
                z = any(self.shape(a) == 'vec' and self.zero_padded(a) for a in args)
            else:
                z = False
            self._zp[n] = z
        return z

    def depth(self, n):
        d = self._depth.get(n)
        if d is None:
            op, args, attr = self.nodes[n]
            if op in ('var', 'const', 'refresh'):
                d = 0
            elif op in ('pack', 'extract'):
                d = max((self.depth(a) for a in args if self.enc(a)), default=0) + 1  # one mask product
            elif op in ('add', 'neg', 'sumslots', 'barrier', 'abs', 'sign', 'netout'):
                # (abs, sign, netout: placeholders until they are lowered)
                d = max(self.depth(a) for a in args if self.enc(a)) if self.enc(n) else 0
            elif op == 'mul':
                a, b = args
                if self.enc(a) and self.enc(b):
                    d = max(self.depth(a), self.depth(b)) + 1
                elif self.enc(n):
                    c, x = (a, b) if self.is_const(a) else (b, a)
                    d = self.depth(x) + (0 if abs(self.cval(c)) == 1.0 else 1)
                else:
                    d = 0
            elif op == 'cheb':
                d = self.depth(args[0]) + cheb_depth(len(attr[0]) - 1)
            else:
                raise ValueError(op)
            self._depth[n] = d
        return d

    def topo(self, root):
        """Nodes reachable from root (or a tuple of roots), children first."""
        roots = root if isinstance(root, tuple) else (root,)
        order, seen = [], set()
        for r in roots:
            stack = [(r, False)]
            while stack:
                n, done = stack.pop()
                if done:
                    order.append(n)
                    continue
                if n in seen:
                    continue
                seen.add(n)
                stack.append((n, True))
                for a in self.args(n):
                    if a not in seen:
                        stack.append((a, False))
        return order

    def users(self, root):
        u = {}
        for n in self.topo(root):
            for a in self.args(n):
                u.setdefault(a, []).append(n)
        return u

    def counts(self, root, chunks: int):
        """Static operation counts; vector operations count once per chunk.
        'sums' counts rotate-and-sum calls (chunks are added first, then one call)."""
        c = dict(ctct=0, ptct=0, add=0, sums=0, cheb=0, refresh=0, refresh_rounds=0)
        for n in self.topo(root):
            if not self.enc(n):
                continue
            op, args, _ = self.nodes[n]
            k = chunks if self.shape(n) == 'vec' else 1
            if op == 'mul':
                a, b = args
                if self.enc(a) and self.enc(b):
                    c['ctct'] += k
                elif abs(self.cval(a if self.is_const(a) else b)) != 1.0:
                    c['ptct'] += k
            elif op in ('add', 'neg'):
                c['add'] += k
            elif op == 'sumslots':
                c['sums'] += 1
                c['add'] += (chunks - 1) if self.shape(args[0]) == 'vec' else 0
            elif op == 'cheb':
                c['cheb'] += k
            elif op == 'refresh':
                c['refresh'] += k
            elif op == 'pack':
                c['ptct'] += sum(1 for a in args if self.enc(a))
                c['add'] += len(args)
            elif op == 'extract':
                c['ptct'] += 1
                c['sums'] += 1
        if c['refresh']:
            c['refresh_rounds'] = max(refresh_layers(self, root).values(), default=0)
        return c

    # ------------------------------------------------------------ evaluation
    def eval_plain(self, root, inputs):
        """Evaluate with numpy: vec leaves are arrays, scal leaves floats."""
        val = {}
        for n in self.topo(root):
            op, args, attr = self.nodes[n]
            if op == 'var':
                v = inputs[attr[0]]
            elif op == 'const':
                v = attr
            elif op == 'add':
                v = val[args[0]] + val[args[1]]
            elif op == 'neg':
                v = -val[args[0]]
            elif op == 'mul':
                v = val[args[0]] * val[args[1]]
            elif op == 'sumslots':
                v = float(np.sum(val[args[0]]))
            elif op == 'cheb':
                coeffs, lo, hi = attr
                t = (2 * np.asarray(val[args[0]]) - (lo + hi)) / (hi - lo)
                v = np.polynomial.chebyshev.chebval(t, coeffs)
            elif op in ('barrier', 'refresh'):
                v = val[args[0]]
            elif op == 'abs':  # exact, before lowering
                v = attr[3] * np.abs(val[args[0]])
            elif op == 'sign':
                v = attr[3] * np.sign(val[args[0]])
            elif op == 'pack':
                v = np.array([float(val[a]) for a in args])
            elif op == 'extract':
                v = float(np.asarray(val[args[0]])[attr[0]])
            elif op == 'netout':
                v = float(np.sort([float(val[a]) for a in args])[attr[0]])
            val[n] = v
        if isinstance(root, tuple):
            return tuple(val[r] for r in root)
        return val[root]

    def size(self, root):
        return len(self.topo(root))


def refresh_layers(G, root) -> Dict[int, int]:
    """Refresh round of every node: the most refreshes on a path into it. The
    refreshes of one round are independent, so they share one interaction."""
    layer: Dict[int, int] = {}
    for n in G.topo(root):
        args = G.args(n)
        layer[n] = max((layer[a] for a in args), default=0) + (G.op(n) == 'refresh')
    return layer
