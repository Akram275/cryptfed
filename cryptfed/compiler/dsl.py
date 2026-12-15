"""Write custom aggregation rules as ordinary Python.

    from cryptfed.compiler import aggregation, approx, norm_sq

    @aggregation
    def trust_fedavg(r, eta=0.5):
        g = r.global_model
        terms = []
        for c in r.clients:
            delta = c.model - g
            trust = approx(lambda t: np.exp(-4 * t), 0.5 * norm_sq(delta), domain=(0, 1))
            terms.append(c.weight / r.total_weight * trust * delta)
        return g + eta * sum(terms)

The function is called once per compilation with symbolic values: encrypted
values (client models, the global model, encrypted client metrics) are
`Encrypted` objects, and plaintext values (sample counts, plaintext metrics,
your own constants) are ordinary Python numbers. Loops over `r.clients` are
unrolled. The recorded computation is then optimised by the compiler.

You can add, subtract and multiply encrypted values, multiply or divide them
by plaintext numbers, sum the entries of a vector (sum_slots, dot, norm_sq,
mean) and apply polynomials (poly, approx). Comparisons, branches on encrypted
values and division by an encrypted value are impossible; the error messages
say what to use instead.

The same rule compiles for CKKS (approximate, any depth) and for BFV/BGV
(exact fixed-point). BFV/BGV cannot rescale, so they suit rules with few
chained products (weighted averages, metric-weighted averages, one distance);
the compiler sizes the plaintext modulus from value_bound and says when a rule
needs CKKS.
"""

import functools
import inspect
import math
from numbers import Number
from typing import Callable, Dict, List, Optional

import numpy as np

from .ir import Graph


class CompilationError(ValueError):
    """The aggregation rule cannot be evaluated homomorphically as written."""


_COMPARE_MSG = (
    "Encrypted values cannot be used in `if`, `while`, `<` or `==`: the server never sees them. "
    "Use minimum(a, b), maximum(a, b), clip(x, lo, hi), absolute(x) or sign(x) from "
    "cryptfed.compiler (polynomial approximations), or a smooth function such as "
    "approx(lambda t: 1 / (1 + np.exp(-k * t)), x, domain=(lo, hi)) for a soft threshold."
)
_DIVIDE_MSG = (
    "FHE cannot divide by an encrypted value. Use divide_at_decryption(numerator, denominator) "
    "to divide the final model after decryption, or approx(lambda t: 1 / t, x, domain=(lo, hi)) "
    "with lo > 0 for an approximate inverse."
)


def _finite(v: float, what: str) -> float:
    if not math.isfinite(v):
        raise CompilationError(
            f"A {what} of the rule is {v}: check the plaintext part of the rule for a "
            f"division by zero or an overflow."
        )
    return v


class _Tracer:
    def __init__(self, model_size: int):
        self.G = Graph()
        self.model_size = model_size
        self.notes: List[str] = []
        self.uses_global_model = False
        # node -> (kind, operands, domain, precision) for results of maximum/minimum,
        # so that a chain max(max(a, b), c) is rebuilt as a balanced tree
        self.chains: Dict[int, tuple] = {}


class Encrypted:
    """A symbolic encrypted value: a model-sized vector or a scalar."""

    __slots__ = ('_t', 'node')

    def __init__(self, tracer: _Tracer, node: int):
        self._t, self.node = tracer, node

    @property
    def shape(self) -> str:
        return 'vector' if self._t.G.shape(self.node) == 'vec' else 'scalar'

    def __repr__(self):
        return f"<Encrypted {self.shape}>"

    # -- arithmetic
    def _lift(self, other):
        if isinstance(other, Encrypted):
            if other._t is not self._t:
                raise CompilationError("Values from two different aggregation traces were mixed.")
            return other.node
        if isinstance(other, (bool, np.bool_)):
            raise CompilationError(_COMPARE_MSG)
        if isinstance(other, np.ndarray) and other.ndim > 0:
            raise CompilationError("Plaintext vectors are not supported yet: use Python numbers as constants.")
        if isinstance(other, (Number, np.number, np.ndarray)):
            if np.iscomplexobj(other):
                raise CompilationError("Complex constants are not supported.")
            return self._t.G.const(_finite(float(other), 'constant'))
        raise CompilationError(f"Cannot combine an encrypted value with {type(other).__name__}.")

    def _wrap(self, node):
        return Encrypted(self._t, node)

    def __add__(self, o):
        return self._wrap(self._t.G.add(self.node, self._lift(o)))

    __radd__ = __add__

    def __sub__(self, o):
        return self._wrap(self._t.G.sub(self.node, self._lift(o)))

    def __rsub__(self, o):
        return self._wrap(self._t.G.sub(self._lift(o), self.node))

    def __mul__(self, o):
        return self._wrap(self._t.G.mul(self.node, self._lift(o)))

    __rmul__ = __mul__

    def __neg__(self):
        return self._wrap(self._t.G.neg(self.node))

    def __pos__(self):
        return self

    # numpy: scalars and arrays combined with an encrypted value land here
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.pop('out', None)
        if method == '__call__' and (out is None or out == (None,)):
            first = inputs[0] is self
            other = inputs[1] if first and len(inputs) > 1 else inputs[0]
            if ufunc is np.add:
                return self.__add__(other)
            if ufunc is np.multiply:
                return self.__mul__(other)
            if ufunc is np.subtract:
                return self.__sub__(other) if first else self.__rsub__(other)
            if ufunc in (np.true_divide, np.divide):
                return self.__truediv__(other) if first else self.__rtruediv__(other)
            if ufunc is np.negative:
                return self.__neg__()
            if ufunc is np.positive:
                return self
            if ufunc is np.power and first:
                return self.__pow__(other)
            if ufunc in (np.absolute, np.fabs):
                return absolute(self)
            if ufunc is np.sign:
                return sign(self)
            if ufunc in (np.maximum, np.fmax):
                return maximum(inputs[0], inputs[1])
            if ufunc in (np.minimum, np.fmin):
                return minimum(inputs[0], inputs[1])
            if ufunc in (np.greater, np.greater_equal, np.less, np.less_equal, np.equal, np.not_equal):
                raise CompilationError(_COMPARE_MSG)
        name = getattr(ufunc, '__name__', str(ufunc))
        if method == 'reduce' and ufunc is np.add:
            raise CompilationError(
                "np.sum cannot sum the entries of an encrypted vector: use sum_slots(x), "
                "mean(x), dot(a, b) or norm_sq(x). To add encrypted values together, "
                "use Python's sum([...])."
            )
        raise CompilationError(
            f"numpy's {name} cannot be applied to an encrypted value. Use "
            f"approx(np.{name}, x, domain=(lo, hi)) for a polynomial approximation, "
            f"or sum_slots / mean / dot / norm_sq for sums over the entries."
        )

    def __truediv__(self, o):
        if isinstance(o, Encrypted):
            raise CompilationError(_DIVIDE_MSG)
        d = float(self._t.G.cval(self._lift(o)))
        if d == 0.0:
            raise ZeroDivisionError("division of an encrypted value by zero")
        return self._wrap(self._t.G.mul(self.node, self._t.G.const(1.0 / d)))

    def __rtruediv__(self, o):
        raise CompilationError(_DIVIDE_MSG)

    def __pow__(self, k):
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise CompilationError("Encrypted values can only be raised to a positive integer power.")
        acc = self.node
        for _ in range(int(k) - 1):
            acc = self._t.G.mul(acc, self.node)
        return self._wrap(acc)

    # -- what is impossible on encrypted data
    def __bool__(self):
        raise CompilationError(_COMPARE_MSG)

    def _no_compare(self, other):
        raise CompilationError(_COMPARE_MSG)

    __lt__ = __le__ = __gt__ = __ge__ = _no_compare

    def __eq__(self, other):
        raise CompilationError(_COMPARE_MSG)

    __hash__ = object.__hash__

    def __abs__(self):
        return absolute(self)

    def __float__(self):
        raise CompilationError(
            "An encrypted value cannot be converted to a Python number: the server " "cannot decrypt it."
        )

    __int__ = __index__ = __float__


def _need(x, what):
    if not isinstance(x, Encrypted):
        raise CompilationError(
            f"{what} expects an encrypted value, got {type(x).__name__}; " f"compute plaintext values with numpy."
        )
    return x


# ------------------------------------------------------------------ functions
def sum_slots(x: Encrypted) -> Encrypted:
    """Sum of all entries of an encrypted vector (an encrypted scalar)."""
    _need(x, 'sum_slots')
    G = x._t.G
    if G.shape(x.node) != 'vec':
        raise CompilationError("sum_slots expects a vector; the value is already a scalar.")
    if not G.zero_padded(x.node):
        raise CompilationError(
            "sum_slots of a vector that had a scalar added to it (or a polynomial "
            "applied to it) would also sum the zero padding of the last ciphertext. "
            "Sum first and add the scalar times r.model_size afterwards."
        )
    return x._wrap(G.sumslots(x.node))


def dot(a: Encrypted, b: Encrypted) -> Encrypted:
    """Inner product of two encrypted vectors."""
    return sum_slots(_need(a, 'dot') * _need(b, 'dot'))


def norm_sq(x: Encrypted) -> Encrypted:
    """Squared Euclidean norm of an encrypted vector."""
    return dot(x, x)


def mean(x: Encrypted) -> Encrypted:
    """Mean of the entries of an encrypted vector."""
    return sum_slots(x) / _need(x, 'mean')._t.model_size


def poly(x: Encrypted, coeffs, domain=None) -> Encrypted:
    """sum_k coeffs[k] * x**k. Give `domain=(lo, hi)`, the range x stays in,
    to let the compiler use the numerically robust Chebyshev evaluator."""
    _need(x, 'poly')
    G = x._t.G
    coeffs = [_finite(float(c), 'polynomial coefficient') for c in coeffs]
    if not coeffs:
        raise CompilationError("poly needs at least one coefficient.")
    acc = G.const(coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = G.add(G.mul(acc, x.node), G.const(c))
    if domain is not None:
        lo, hi = (float(v) for v in domain)
        if not lo < hi:
            raise CompilationError("domain must be (lo, hi) with lo < hi.")
        G.domains[x.node] = (lo, hi)
        if G.enc(acc):
            G.domains[acc] = polynomial_range(coeffs, lo, hi)
    return x._wrap(acc)


# ---------------------------------------------------------------- comparisons
def _domain(domain, what):
    if domain is None:
        return None
    lo, hi = (_finite(float(v), f'{what} domain bound') for v in domain)
    if not lo < hi:
        raise CompilationError("domain must be (lo, hi) with lo < hi.")
    return lo, hi


def _precision(p, what):
    p = float(p)
    if not 0 < p < 1:
        raise CompilationError(f"{what}: precision must be between 0 and 1 (a fraction of the domain).")
    return p


def _cmp(op, x, rng, precision, scale=1.0):
    G = x._t.G
    if not G.enc(x.node):
        v = G.cval(x.node) if G.is_const(x.node) else None
        if v is not None:
            return x._wrap(G.const(scale * (abs(v) if op == 'abs' else float(np.sign(v)))))
    lo, hi = rng if rng is not None else (None, None)
    return x._wrap(G.compare(op, x.node, lo, hi, precision, scale))


def absolute(x: Encrypted, domain=None, precision: float = 1e-3) -> Encrypted:
    """|x|, as a polynomial valid while x stays in `domain` = (lo, hi).

    Without a domain, the compiler derives one from value_bound and the rule
    (interval arithmetic), which can be much wider than the real range: a
    declared domain gives a cheaper and more accurate circuit. The error is at
    most precision * max(|lo|, |hi|); explain() reports the circuit chosen. A
    value outside the domain gives a wrong result (and, far outside, a
    decryption failure), so take the domain from a bound the inputs respect."""
    _need(x, 'absolute')
    return _cmp('abs', x, _domain(domain, 'absolute'), _precision(precision, 'absolute'))


def sign(x: Encrypted, domain=None, precision: float = 1e-2) -> Encrypted:
    """sign(x) in {-1, 0, 1}, as a polynomial valid while x stays in `domain`.

    Exact (within 1e-3) when |x| >= precision * max(|lo|, |hi|); closer to zero
    the result moves smoothly between -1 and 1, and sign(0) = 0."""
    _need(x, 'sign')
    return _cmp('sign', x, _domain(domain, 'sign'), _precision(precision, 'sign'))


def _pair(a, b, what):
    if isinstance(a, Encrypted):
        return a, b
    if isinstance(b, Encrypted):
        return b, a
    raise CompilationError(f"{what} needs at least one encrypted operand (use np.{what} for plaintext).")


def _span(domain, what):
    """Range of a - b when a and b both lie in domain."""
    d = _domain(domain, what)
    return None if d is None else (d[0] - d[1], d[1] - d[0])


def _extreme2(kind, x, y, span, precision):
    """max (kind = 1) or min (kind = -1) of x (encrypted) and y, as
    (x + y) / 2 +- |x - y| / 2: a maximum and a minimum of the same pair share
    their |x - y| (hash-consing), so a compare-exchange costs one |.|."""
    a = _cmp('abs', x - y, span, precision, 0.5)
    return (x + y) * 0.5 + a if kind > 0 else (x + y) * 0.5 - a


def _extreme(kind, a, b, domain, precision, what):
    x, y = _pair(a, b, what)
    t = x._t
    span, p = _span(domain, what), _precision(precision, what)
    key = (kind, span, p)

    def operands(v):
        if isinstance(v, Encrypted):
            c = t.chains.get(v.node)
            if c is not None and c[0] == key:
                return c[1]
        return (v,)

    ops = operands(x) + operands(y)
    out = _tree(kind, list(ops), span, p)
    t.chains[out.node] = (key, ops)
    return out


def _tree(kind, ops, span, p):
    """Balanced tree of pairwise extremes (depth log2 n instead of n - 1)."""
    while len(ops) > 1:
        nxt = []
        for i in range(0, len(ops) - 1, 2):
            a, b = ops[i], ops[i + 1]
            if not isinstance(a, Encrypted):
                a, b = b, a
            nxt.append(
                _extreme2(kind, a, b, span, p)
                if isinstance(a, Encrypted)
                else float(max(a, b) if kind > 0 else min(a, b))
            )
        if len(ops) % 2:
            nxt.append(ops[-1])
        ops = nxt
    return ops[0]


def maximum(a, b, domain=None, precision: float = 1e-3) -> Encrypted:
    """The entry-wise maximum of a and b (one may be a plain number), computed as
    (a + b) / 2 + |a - b| / 2. `domain` = (lo, hi) bounds both operands; the
    error is at most precision * (hi - lo) / 2. See absolute().

    A chain written as a loop, m = maximum(m, x), is evaluated as a balanced
    tree: the maximum of n values costs log2(n) comparisons in depth, not n - 1."""
    return _extreme(1, a, b, domain, precision, 'maximum')


def minimum(a, b, domain=None, precision: float = 1e-3) -> Encrypted:
    """The entry-wise minimum of a and b, computed as (a + b) / 2 - |a - b| / 2.
    See maximum()."""
    return _extreme(-1, a, b, domain, precision, 'minimum')


def clip(x: Encrypted, lo: float, hi: float, domain=None, precision: float = 1e-3) -> Encrypted:
    """x clipped to [lo, hi] entry-wise, computed with one absolute-value depth as
    (lo + hi) / 2 + |x - lo| / 2 - |x - hi| / 2. `domain` bounds x itself (the
    range clipping has to handle); the error is at most precision * max|x - bound|."""
    _need(x, 'clip')
    lo, hi = _finite(float(lo), 'clip bound'), _finite(float(hi), 'clip bound')
    if not lo < hi:
        raise CompilationError("clip needs lo < hi.")
    d = _domain(domain, 'clip')
    p = _precision(precision, 'clip')
    r_lo = None if d is None else (d[0] - lo, d[1] - lo)
    r_hi = None if d is None else (d[0] - hi, d[1] - hi)
    return ((lo + hi) / 2 + _cmp('abs', x - lo, r_lo, p, 0.5)) - _cmp('abs', x - hi, r_hi, p, 0.5)


def polynomial_range(coeffs, lo: float, hi: float):
    """(min, max) of the polynomial sum_k coeffs[k] t^k for t in [lo, hi], from
    its values at the end points and at the real critical points inside."""
    P = np.polynomial.Polynomial(coeffs)
    points = [lo, hi]
    if P.degree() >= 2:
        points += [r.real for r in P.deriv().roots() if abs(r.imag) <= 1e-9 * (1 + abs(r.real)) and lo < r.real < hi]
    values = P(np.array(points + list(np.linspace(lo, hi, 257))))
    rlo, rhi = float(np.min(values)), float(np.max(values))
    margin = 1e-9 * max(1.0, abs(rlo), abs(rhi))
    return rlo - margin, rhi + margin


def approx(fn: Callable, x: Encrypted, domain, degree: int = 7) -> Encrypted:
    """Polynomial approximation of fn(x), valid while x stays in `domain`.

    fn is any numpy-vectorised function (exp, sigmoid, 1/t on lo > 0, ...). The
    polynomial is the Chebyshev interpolant of the given degree; its maximum
    error on the domain is reported by CompiledAggregation.explain(). Outside
    the domain the approximation diverges quickly, so choose the domain from a
    bound you can guarantee (e.g. a norm bound enforced by clipping)."""
    _need(x, 'approx')
    lo, hi = (float(v) for v in domain)
    if not lo < hi:
        raise CompilationError("domain must be (lo, hi) with lo < hi.")
    if not 1 <= degree <= 63:
        raise CompilationError("degree must be between 1 and 63.")
    grid = np.linspace(lo, hi, 2001)
    try:
        values = np.asarray(fn(grid), dtype=float)
        if values.shape != grid.shape:
            raise TypeError
    except (TypeError, ValueError):
        # Not numpy-vectorised (e.g. math.exp): apply it entry by entry.
        fn = np.vectorize(fn, otypes=[float])
        values = fn(grid)
    if not np.all(np.isfinite(values)):
        bad = float(grid[~np.isfinite(values)][0])
        raise CompilationError(
            f"approx: the function is not finite at {bad:g}, inside domain=({lo:g}, {hi:g}). "
            f"Choose a domain where it is defined (e.g. lo > 0 for log or 1/t)."
        )
    cheb = np.polynomial.chebyshev.Chebyshev.interpolate(fn, degree, domain=[lo, hi])
    err = float(np.max(np.abs(cheb(grid) - fn(grid))))
    name = getattr(fn, '__name__', 'fn')
    x._t.notes.append(f"approx({name}) degree {degree} on [{lo:g}, {hi:g}]: max error {err:.2e}")
    coeffs = cheb.convert(kind=np.polynomial.Polynomial).coef
    scale = max(1.0, float(np.max(np.abs(values))))
    if np.max(np.abs(np.polynomial.polynomial.polyval(grid, coeffs) - cheb(grid))) <= 1e-9 * scale:
        # the power basis holds the polynomial: the compiler may rewrite it,
        # with rounding errors up to the interpolant's own error
        x._t.G.tolerances[x.node] = err / scale
        return poly(x, coeffs, domain=(lo, hi))
    # Its power-basis coefficients have lost the polynomial to rounding (high
    # degree on a wide or off-centre domain): keep the Chebyshev series.
    G = x._t.G
    G.domains[x.node] = (lo, hi)
    node = G.cheb(x.node, cheb.coef, lo, hi)
    out = cheb(grid)
    margin = 1e-9 * scale
    G.domains[node] = (float(np.min(out)) - margin, float(np.max(out)) + margin)
    return x._wrap(node)


class DividedResult:
    """Result of divide_at_decryption: an encrypted numerator and scalar denominator."""

    __slots__ = ('numerator', 'denominator')

    def __init__(self, numerator, denominator):
        self.numerator, self.denominator = numerator, denominator


def divide_at_decryption(numerator: Encrypted, denominator: Encrypted) -> DividedResult:
    """Return numerator / denominator, the division being done after decryption.

    The encrypted scalar `denominator` is decrypted on its own by the decryption
    parties (who then see its value, e.g. a sum of trust scores)."""
    _need(numerator, 'divide_at_decryption')
    if isinstance(denominator, Encrypted):
        if denominator.shape != 'scalar':
            raise CompilationError("The denominator of divide_at_decryption must be a scalar.")
        return DividedResult(numerator, denominator)
    return numerator / denominator


# ------------------------------------------------------------------ round view
class ClientView:
    """One participating client, as seen by an aggregation rule."""

    def __init__(self, tracer, index, client_id, weight, metric_kinds, metric_values):
        self._t, self.index, self.id = tracer, index, client_id
        #: plaintext sample count (FederatedClient.weight)
        self.weight = float(weight)
        #: the client's encrypted model vector
        self.model = Encrypted(tracer, tracer.G.var(f'client{index}.model', 'vec'))
        self._kinds, self._values = metric_kinds, metric_values

    def metric(self, name: str):
        """A metric the client sent with its update: an Encrypted scalar if it was
        declared 'encrypted', else a Python float."""
        if name not in self._kinds:
            raise CompilationError(
                f"Metric '{name}' was not declared. Declare it with "
                f"@aggregation(metrics={{'{name}': 'encrypted' or 'plain'}})."
            )
        if self._kinds[name] == 'encrypted':
            return Encrypted(self._t, self._t.G.var(f'client{self.index}.metric.{name}', 'scal'))
        # Before a session the values are unknown: distinct, non-round placeholders
        # make the weights derived from them as inexact as real ones (BFV/BGV size
        # the plaintext modulus from them).
        return float(self._values.get(name, 1.0 + (0.6180339887498949 * (self.index + 1)) % 1.0))

    __getitem__ = metric


class AggregationRound:
    """What an aggregation rule sees: the participating clients and the global model."""

    def __init__(self, tracer, clients: List[ClientView]):
        self._t = tracer
        self.clients = clients
        self.num_clients = len(clients)
        self.total_weight = float(sum(c.weight for c in clients))
        self.model_size = tracer.model_size

    @property
    def global_model(self) -> Encrypted:
        """The encrypted global model the clients started this round from."""
        self._t.uses_global_model = True
        return Encrypted(self._t, self._t.G.var('global_model', 'vec'))


# ------------------------------------------------------------------ decorator
class Aggregation:
    """A custom aggregation rule; pass it to CrypTFed(custom_aggregation=...)."""

    def __init__(
        self,
        fn: Callable,
        metrics: Optional[Dict[str, str]] = None,
        name: Optional[str] = None,
        params: Optional[dict] = None,
        value_bound: float = 8.0,
        precision_bits: Optional[int] = None,
    ):
        self.fn = fn
        if not value_bound > 0:
            raise ValueError("value_bound must be positive.")
        if precision_bits is not None and not 4 <= int(precision_bits) <= 30:
            raise ValueError("precision_bits must be between 4 and 30.")
        #: bound on |every encrypted input| (models and encrypted metrics); enforced by BFV/BGV
        self.value_bound = float(value_bound)
        #: BFV/BGV only: inputs are quantized to multiples of 2^-precision_bits
        #: (None: the finest of 16, 14, ..., 8 bits that fits the plaintext modulus)
        self.precision_bits = int(precision_bits) if precision_bits is not None else None
        self.metrics = dict(metrics or {})
        for k, v in self.metrics.items():
            if v not in ('encrypted', 'plain'):
                raise ValueError(f"Metric '{k}' must be declared 'encrypted' or 'plain', not {v!r}.")
        self.name: str = name or str(getattr(fn, '__name__', 'custom_aggregation'))
        self.params = dict(params or {})
        functools.update_wrapper(self, fn)

    def with_params(self, **params) -> 'Aggregation':
        """The same rule with keyword arguments bound, e.g. rule.with_params(eta=0.1)."""
        sig = inspect.signature(self.fn)
        for k in params:
            if k not in sig.parameters:
                raise TypeError(f"{self.name}() has no parameter '{k}'.")
        return Aggregation(
            self.fn, self.metrics, self.name, {**self.params, **params}, self.value_bound, self.precision_bits
        )

    def trace(self, num_clients: int, model_size: int, weights=None, client_ids=None, metric_values=None):
        tracer = _Tracer(model_size)
        # Placeholder sample counts before a session: never exactly 1 (a product by
        # 1 is free, which would under-size the context for real counts).
        weights = list(weights) if weights is not None else [1.5 + 0.137 * i for i in range(num_clients)]
        client_ids = list(client_ids) if client_ids is not None else [f'client_{i}' for i in range(num_clients)]
        metric_values = metric_values or [{} for _ in range(num_clients)]
        clients = [
            ClientView(tracer, i, client_ids[i], weights[i], self.metrics, metric_values[i]) for i in range(num_clients)
        ]
        out = self.fn(AggregationRound(tracer, clients), **self.params)
        if isinstance(out, DividedResult):
            model, divisor = out.numerator, out.denominator
        else:
            model, divisor = out, None
        if not isinstance(model, Encrypted):
            raise CompilationError(
                f"The rule must return the new encrypted global model, got " f"{type(model).__name__}."
            )
        if tracer.G.is_const(model.node):
            raise CompilationError(
                f"The rule's result is the constant {tracer.G.cval(model.node):g}: it does "
                f"not depend on any encrypted input (e.g. every weight is 0)."
            )
        if model.shape != 'vector':
            raise CompilationError("The rule returned a scalar; it must return a model-sized vector.")
        roots = (model.node,) if divisor is None else (model.node, divisor.node)
        return tracer, roots

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __repr__(self):
        return f"<Aggregation {self.name}>"


def aggregation(
    fn: Optional[Callable] = None,
    *,
    metrics: Optional[Dict[str, str]] = None,
    name: Optional[str] = None,
    value_bound: float = 8.0,
    precision_bits: Optional[int] = None,
):
    """Decorator turning `def rule(r): ...` into an Aggregation.

    metrics: client metrics the rule reads with c.metric(name), declared as
    'encrypted' (sent encrypted, an Encrypted scalar in the rule) or 'plain'.

    value_bound: every encrypted input (model weights, encrypted metrics) lies in
        [-value_bound, value_bound]. BFV/BGV size the plaintext modulus from it
        and encryption rejects larger values. CKKS uses it to decide whether
        the outputs need a spare level (CKKS holds values below about 2^16 at
        the last level of a context).

    BFV/BGV only (exact fixed-point arithmetic):
    precision_bits: inputs are rounded to multiples of 2^-precision_bits. By
        default the compiler picks the finest of 16, 14, 12, 10, 8 that fits.
    """
    if fn is None:
        return lambda f: Aggregation(f, metrics, name, value_bound=value_bound, precision_bits=precision_bits)
    return Aggregation(fn, metrics, name, value_bound=value_bound, precision_bits=precision_bits)
