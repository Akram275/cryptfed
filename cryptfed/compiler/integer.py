"""Exact fixed-point lowering of aggregation graphs for BFV and BGV.

BFV and BGV compute exactly on integers modulo a plaintext modulus t, with no
rescaling. A real value v is therefore carried as an integer X ~ v * S, where S
is a positive integer *scale* tracked by the compiler for every node:

  * an encrypted input (client model, global model, metric) has S = 2^b, the
    quantisation scale of the manager (b = precision bits, 16 by default);
  * a plaintext constant c is written as p / q. In 'exact' mode c is kept as an
    exact fraction when its denominator is small (a sample-count weight w_i / W
    becomes w_i / W exactly); in 'binary' mode it is rounded to p / 2^k with
    about `precision_bits` significant bits. x * c multiplies by p and the
    scale by q;
  * a product of two encrypted values multiplies the scales;
  * a sum brings its terms to a common scale (their lcm), by multiplying a term
    by an integer, folded into the term's own constant when it has one;
  * adding a plaintext constant adds round(c * S).

Nothing is ever divided, so the result is exact modulo t, and intermediate
values may wrap around freely: only the outputs must satisfy |X| < t/2. Their
bound comes from interval analysis (inputs are bounded by the rule's
value_bound, and by the domains declared with poly/approx). The decryption
parties divide the output by its scale; with divide_at_decryption both scales
are accounted for.

Noise is not tracked by levels as in CKKS but by bits: multiplying by an
integer k adds about log2|k| bits of noise, sums add their fan-in, a slot sum
adds log2(N). OpenFHE's parameters leave about t/2 bits of slack for a context
of exactly the ciphertext-product depth, and about t bits per extra level; the
compiler adds levels accordingly (BGV always needs one more, measured).
"""

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .dsl import CompilationError

#: Largest plaintext modulus that OpenFHE 1.5 handles reliably (measured: BFV
#: products fail at 50 bits and depth 3; BGV parameter generation fails at 39 bits).
MAX_T_BITS = {'bfv': 45, 'bgv': 38}
MIN_T_BITS = 20
#: Slot sums rotate log2(N) times; N <= 65536 for the depths CrypTFed uses.
SUM_NOISE_BITS = 16


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:  # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def plaintext_prime(bits: int, two_n: int = 1 << 17) -> int:
    """Largest prime t < 2^bits with t = 1 mod two_n (packing needs t = 1 mod 2N)."""
    k = (1 << bits) // two_n
    while k > 0:
        k -= 1
        if is_prime(k * two_n + 1):
            return k * two_n + 1
    raise ValueError(f"No {bits}-bit prime is 1 modulo {two_n}.")


def extra_levels(noise_bits: float, t_bits: int, scheme: str) -> int:
    """Levels to add to the ciphertext-product depth so that noise_bits fit."""
    base = 1 if scheme == 'bgv' else 0
    free = t_bits / 2 - 2
    if noise_bits <= free:
        return base
    return base + math.ceil((noise_bits - free) / (t_bits - 4))


# ------------------------------------------------------------------ intervals
def intervals(
    G, roots, value_bound: float, model_size: int, domains: Optional[Dict[int, Tuple[float, float]]] = None
) -> Dict[int, Tuple[float, float]]:
    """Value range of every node, inputs in [-value_bound, value_bound]; ranges
    declared with poly(domain=...) / approx are trusted, and so are `domains`
    (e.g. the ranges of polynomial bases, see passes.base_domains)."""
    domains = domains or {}
    iv: Dict[int, Any] = {}
    for n in G.topo(roots):
        op, args, attr = G.nodes[n]
        if op == 'var':
            r = (-value_bound, value_bound)
        elif op == 'const':
            r = (attr, attr)
        elif op == 'neg':
            lo, hi = iv[args[0]]
            r = (-hi, -lo)
        elif op == 'add':
            (a, b), (c, d) = iv[args[0]], iv[args[1]]
            r = (a + c, b + d)
        elif op == 'mul':
            (a, b), (c, d) = iv[args[0]], iv[args[1]]
            if args[0] == args[1]:
                r = (0.0 if a <= 0 <= b else min(a * a, b * b), max(a * a, b * b))
            else:
                p = (a * c, a * d, b * c, b * d)
                r = (min(p), max(p))
        elif op == 'sumslots':
            lo, hi = iv[args[0]]
            k = model_size if G.shape(args[0]) == 'vec' else 1
            r = (lo * k, hi * k)
        elif op == 'cheb':
            # |T_k| <= 1 on the series' domain
            b = float(sum(abs(c) for c in attr[0]))
            r = (-b, b)
        elif op in ('barrier', 'refresh', 'extract'):
            r = iv[args[0]]
        elif op in ('pack', 'netout'):
            ends = [iv[a] for a in args] + ([(attr[0], attr[0])] if op == 'pack' else [])
            r = (min(e[0] for e in ends), max(e[1] for e in ends))
        elif op in ('abs', 'sign'):
            lo, hi = iv[args[0]]
            if attr[0] is not None:
                lo, hi = attr[0], attr[1]
            m = abs(attr[3]) * (max(abs(lo), abs(hi)) if op == 'abs' else 1.0)
            r = (0.0, m) if (op == 'abs' and attr[3] >= 0) else ((-m, 0.0) if op == 'abs' else (-m, m))
        else:
            raise CompilationError(f"Operation '{op}' cannot be evaluated by BFV/BGV.")
        for dom in (G.domains.get(n), domains.get(n)):
            if dom is not None:
                clamped = (max(r[0], dom[0]), min(r[1], dom[1]))
                r = clamped if clamped[0] <= clamped[1] else dom
        iv[n] = r
    return iv


def _log2_add(a: float, b: float) -> float:
    """log2(2^a + 2^b) without overflow."""
    hi, lo = max(a, b), min(a, b)
    return hi + math.log2(1.0 + 2.0 ** (lo - hi))


# ------------------------------------------------------------------ constants
#: Exact mode keeps a constant as a fraction p/q with q up to this bound: sample-
#: count weights w_i / W share the denominator W (a round's total sample count),
#: so a weighted sum costs log2(W) bits of scale, however many clients there are.
MAX_EXACT_DENOMINATOR = 1 << 32


def encode_constant(c: float, mode: str, precision_bits: int) -> Tuple[int, int, float]:
    """c ~ p / q. Returns (p, q, relative error)."""
    if c == int(c) and abs(c) < 2**40:
        return int(c), 1, 0.0
    if mode == 'exact':
        f = Fraction(c).limit_denominator(MAX_EXACT_DENOMINATOR)
        if abs(float(f) - c) <= 1e-12 * abs(c):
            return f.numerator, f.denominator, 0.0
    # precision_bits significant bits, whatever the magnitude: a weight of 1e-5
    # is as precise as one of 0.5 (if that makes the scale too large for the
    # plaintext modulus, the compiler lowers the input precision instead).
    e = math.floor(math.log2(abs(c)))
    k = max(0, precision_bits - e - 1)
    p = round(Fraction(c) * (1 << k))
    return p, 1 << k, abs(p / (1 << k) - c) / abs(c)


# ------------------------------------------------------------------ the plan
@dataclass
class IntegerPlan:
    """A straight-line integer program. ops[i] = (kind, args, value, shape):
    ('in', (), name, shape)     encrypted input
    ('mulc', (i,), k, shape)    times the integer k
    ('addc', (i,), k, shape)    plus k in every slot
    ('add', (i, j)) ('neg', (i,)) ('mul', (i, j)) ('sum', (i,))
    """

    ops: List[Tuple[str, tuple, Any, str]]
    outputs: Tuple[int, ...]
    scales: Tuple[int, ...]  # output scales
    out_bits: int  # bits of the largest |output integer|
    depth: int  # ciphertext-product depth
    noise_bits: float
    mode: str
    leaf_bits: int
    max_const_error: float = 0.0
    counts: Dict[str, int] = field(default_factory=dict)

    def t_bits(self) -> int:
        """Plaintext modulus size so that every output fits in (-t/2, t/2)."""
        return max(MIN_T_BITS, self.out_bits + 2)

    def context_depth(self, t_bits: int, scheme: str) -> int:
        return max(1, self.depth + extra_levels(self.noise_bits, t_bits, scheme))

    def eval_int(self, inputs: Dict[str, Any]):
        """Exact evaluation on Python integers (inputs: integer arrays / ints)."""
        val: List[Any] = []
        for kind, args, v, shape in self.ops:
            if kind == 'in':
                x = inputs[v]
                r = np.asarray(x, dtype=object) if shape == 'vec' else int(x)
            elif kind == 'mulc':
                r = val[args[0]] * v
            elif kind == 'addc':
                r = val[args[0]] + v
            elif kind == 'add':
                r = val[args[0]] + val[args[1]]
            elif kind == 'neg':
                r = -val[args[0]]
            elif kind == 'mul':
                r = val[args[0]] * val[args[1]]
            elif kind == 'sum':
                r = sum(val[args[0]]) if self.ops[args[0]][3] == 'vec' else val[args[0]]
            val.append(r)
        return tuple(val[o] for o in self.outputs)


def output_bounds(G, roots, value_bound: float, model_size: int) -> Tuple[float, ...]:
    """max |value| of every root for inputs in [-value_bound, value_bound]."""
    from .passes import base_domains

    iv = intervals(G, roots, value_bound, model_size, base_domains(G, roots))
    return tuple(max(abs(iv[r][0]), abs(iv[r][1])) for r in roots)


def lower_integer(
    G,
    roots,
    *,
    mode: str,
    leaf_bits: int,
    precision_bits: int,
    value_bound: float,
    model_size: int,
    out_bounds: Optional[Tuple[float, ...]] = None,
) -> IntegerPlan:
    """Lower an optimised graph to an IntegerPlan (raises CompilationError).

    out_bounds: known bounds on the outputs (e.g. computed on the graph as
    written, where declared polynomial ranges are still attached); the tighter
    of these and this graph's own interval bounds is used."""
    for n in G.topo(roots):
        if G.op(n) == 'cheb':
            raise CompilationError("Chebyshev series need CKKS.")
    consts: Dict[float, Tuple[int, int, float]] = {}

    def const(c):
        if c not in consts:
            consts[c] = encode_constant(c, mode, precision_bits)
        return consts[c]

    S: Dict[int, int] = {}

    def scale(n):
        if n in S:
            return S[n]
        op, args, attr = G.nodes[n]
        if op == 'var':
            s = 1 << leaf_bits
        elif op in ('neg', 'sumslots'):
            s = scale(args[0])
        elif op == 'mul':
            a, b = args
            if G.enc(a) and G.enc(b):
                s = scale(a) * scale(b)
            else:
                c, x = (a, b) if G.is_const(a) else (b, a)
                s = scale(x) * const(G.cval(c))[1]
        elif op == 'add':
            a, b = args
            if G.enc(a) and G.enc(b):
                s = math.lcm(scale(a), scale(b))
            else:
                s = scale(a if G.enc(a) else b)
        else:
            raise CompilationError(f"Operation '{op}' cannot be evaluated by BFV/BGV.")
        S[n] = s
        return s

    ops: List[Tuple[str, tuple, Any, str]] = []
    memo: Dict[Tuple[int, int], int] = {}

    def push(kind, args, value, shape):
        ops.append((kind, tuple(args), value, shape))
        return len(ops) - 1

    def mulc(i, k, shape):
        if k == 1:
            return i
        if k == -1:
            return push('neg', (i,), None, shape)
        return push('mulc', (i,), k, shape)

    def emit(n, T):
        """Ops index of a ciphertext holding value(n) * T (T a multiple of scale(n))."""
        key = (n, T)
        if key in memo:
            return memo[key]
        op, args, attr = G.nodes[n]
        sh = G.shape(n)
        s = scale(n)
        f = T // s
        if op == 'var':
            r = mulc(push('in', (), attr[0], sh), f, sh)
        elif op == 'neg':
            r = push('neg', (emit(args[0], T),), None, sh)
        elif op == 'sumslots':
            r = push('sum', (emit(args[0], T),), None, sh)
        elif op == 'mul':
            a, b = args
            if G.enc(a) and G.enc(b):
                r = mulc(push('mul', (emit(a, scale(a)), emit(b, scale(b))), None, sh), f, sh)
            else:
                c, x = (a, b) if G.is_const(a) else (b, a)
                p, q, _ = const(G.cval(c))
                r = mulc(emit(x, scale(x)), p * f, sh)
        elif op == 'add':
            a, b = args
            if G.enc(a) and G.enc(b):
                r = push('add', (emit(a, T), emit(b, T)), None, sh)
            else:
                c, x = (a, b) if G.is_const(a) else (b, a)
                k = round(Fraction(G.cval(c)) * T)  # T can exceed the float range
                r = emit(x, T) if k == 0 else push('addc', (emit(x, T),), k, sh)
        memo[key] = r
        return r

    outs = tuple(emit(r, scale(r)) for r in roots)
    scales = tuple(scale(r) for r in roots)

    # Output size from the value ranges (one bit of slack for rounding).
    own = output_bounds(G, roots, value_bound, model_size)
    out_bits = 0
    for i, s in enumerate(scales):
        m = min(own[i], out_bounds[i]) if out_bounds is not None else own[i]
        if not math.isfinite(m):
            raise CompilationError(
                "The rule's output is unbounded for inputs in [-value_bound, value_bound] "
                "(the value range overflows); it cannot be sized for BFV/BGV."
            )
        # bit_length(ceil(m * s)) = ceil(log2(m * s + 1)), in exact arithmetic (s can be huge)
        out_bits = max(out_bits, math.ceil(Fraction(m) * s).bit_length() + 1)

    # Ciphertext-product depth and noise bits along every path.
    depth: List[int] = []
    noise: List[float] = []
    counts = dict(ctct=0, ptct=0, add=0, sums=0)
    for kind, args, v, _shape in ops:
        if kind == 'in':
            d, nb = 0, 0.0
        elif kind == 'mulc':
            d, nb = depth[args[0]], noise[args[0]] + math.log2(abs(v))
            counts['ptct'] += 1
        elif kind in ('addc', 'neg'):
            d, nb = depth[args[0]], noise[args[0]]
            counts['add'] += 1
        elif kind == 'add':
            d = max(depth[a] for a in args)
            nb = _log2_add(noise[args[0]], noise[args[1]])
            counts['add'] += 1
        elif kind == 'mul':
            d = max(depth[a] for a in args) + 1
            nb = _log2_add(noise[args[0]], noise[args[1]])
            counts['ctct'] += 1
        elif kind == 'sum':
            d, nb = depth[args[0]], noise[args[0]] + SUM_NOISE_BITS
            counts['sums'] += 1
        depth.append(d)
        noise.append(nb)
    return IntegerPlan(
        ops=ops,
        outputs=outs,
        scales=scales,
        out_bits=out_bits,
        depth=max(depth[o] for o in outs),
        noise_bits=max(noise[o] for o in outs),
        mode=mode,
        leaf_bits=leaf_bits,
        max_const_error=max((e for _, _, e in consts.values()), default=0.0),
        counts=counts,
    )


# ------------------------------------------------------------------ noise check
def check_noise(
    plan: IntegerPlan,
    cc: Any,
    public_key: Any,
    decrypt: Any,
    value_bound: float,
    chunks: int = 1,
    margin_bits: int = 4,
    seed: int = 0,
) -> bool:
    """Does `plan` decrypt exactly in this context, with margin_bits to spare?

    How much noise BFV/BGV tolerate depends on the moduli OpenFHE picks for a
    given depth and plaintext modulus, which no simple formula follows (measured:
    after one product the slack is 21 bits at t = 2^30 but 11 at t = 2^40, and a
    slot sum costs 11 to 38 bits). So the plan is run once, in a context with the
    session's parameters and a throwaway key: every input at +-value_bound with
    random signs (the largest messages), vectors in `chunks` ciphertexts. The
    outputs must decrypt to the exact result even after a further multiplication
    by 2^margin_bits, i.e. with that many bits of noise to spare.

    decrypt(ciphertext) returns the decrypted plaintext (with the session's kind
    of keys: a single key, or threshold shares fused).
    """
    t = cc.GetPlaintextModulus()
    N = cc.GetRingDimension()
    rng = np.random.default_rng(seed)
    M = max(1, int(round(value_bound * (1 << plan.leaf_bits))))

    def centred(v):
        v %= t
        return v - t if v > t // 2 else v

    ints, bindings = {}, {}
    for kind, _, name, shape in plan.ops:
        if kind != 'in' or name in ints:
            continue
        if shape == 'vec':
            x = rng.choice([-M, M], size=chunks * N)
            ints[name] = x
            bindings[name] = [
                cc.Encrypt(public_key, cc.MakePackedPlaintext(x[i * N : (i + 1) * N].tolist())) for i in range(chunks)
            ]
        else:
            v = int(rng.choice([-M, M]))
            ints[name] = v
            bindings[name] = cc.Encrypt(public_key, cc.MakePackedPlaintext([v] * N))
    try:
        outputs, _ = execute_integer(plan, bindings, cc, N)
    except RuntimeError:
        return False
    expected = plan.eval_int(ints)

    def boosted(ct):
        # times 2^margin_bits by doubling: noise grows like a constant product's,
        # but no level is needed (BGV would mod-reduce a plaintext product)
        for _ in range(margin_bits):
            ct = cc.EvalAdd(ct, ct)
        return ct

    for out, exp in zip(outputs, expected):
        cts = out if isinstance(out, list) else [out]
        exp = np.broadcast_to(np.asarray(exp, dtype=object), (len(cts) * N,))
        for i, ct in enumerate(cts):
            for factor, ctx in ((1, ct), (1 << margin_bits, boosted(ct))):
                try:
                    pt = decrypt(ctx)
                except RuntimeError:
                    return False
                pt.SetLength(N)
                got = pt.GetPackedValue()
                want = exp[i * N : (i + 1) * N]
                if any(centred(int(g) - int(w) * factor) != 0 for g, w in zip(got, want)):
                    return False
    return True


# ------------------------------------------------------------------ runtime
def execute_integer(plan: IntegerPlan, bindings: Dict[str, Any], cc: Any, slot_count: int):
    """Run the plan with an OpenFHE BFV/BGV context. Vector inputs are lists of
    ciphertext chunks, scalar inputs one ciphertext holding the value in every
    slot. Returns (outputs, stats): chunk lists for vectors, a ciphertext for scalars."""
    import time

    t = cc.GetPlaintextModulus()
    plain = {}

    def encode(k):
        k %= t
        if k > t // 2:
            k -= t
        if k not in plain:
            plain[k] = cc.MakePackedPlaintext([k] * slot_count)
        return plain[k]

    def each(v, fn):
        return [fn(c) for c in v] if isinstance(v, list) else fn(v)

    def pair(a, b, fn):
        if isinstance(a, list) or isinstance(b, list):
            k = len(a) if isinstance(a, list) else len(b)
            a = a if isinstance(a, list) else [a] * k
            b = b if isinstance(b, list) else [b] * k
            return [fn(x, y) for x, y in zip(a, b)]
        return fn(a, b)

    stats = dict(ctct=0, ptct=0, sums=0, seconds=0.0)
    t0 = time.perf_counter()
    val: List[Any] = []
    for kind, args, v, _shape in plan.ops:
        if kind == 'in':
            x = bindings[v]
            r = [getattr(c, 'data', c) for c in x] if isinstance(x, (list, tuple)) else getattr(x, 'data', x)
        elif kind == 'mulc':
            p = encode(v)
            r = each(val[args[0]], lambda c: cc.EvalMult(c, p))
            stats['ptct'] += len(r) if isinstance(r, list) else 1
        elif kind == 'addc':
            p = encode(v)
            r = each(val[args[0]], lambda c: cc.EvalAdd(c, p))
        elif kind == 'neg':
            r = each(val[args[0]], cc.EvalNegate)
        elif kind == 'add':
            r = pair(val[args[0]], val[args[1]], cc.EvalAdd)
        elif kind == 'mul':
            r = pair(val[args[0]], val[args[1]], cc.EvalMult)
            stats['ctct'] += len(r) if isinstance(r, list) else 1
        elif kind == 'sum':
            x = val[args[0]]
            cts = x if isinstance(x, list) else [x]
            acc = cts[0]
            for c in cts[1:]:
                acc = cc.EvalAdd(acc, c)
            r = cc.EvalSum(acc, slot_count)
            stats['sums'] += 1
        val.append(r)
    stats['seconds'] = time.perf_counter() - t0
    return [val[o] for o in plan.outputs], stats
