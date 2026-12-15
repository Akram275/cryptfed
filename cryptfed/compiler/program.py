"""Compile an Aggregation into an optimised, executable graph (CKKS, BFV or BGV)."""

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from . import certificate, compare, passes
from . import cost as cost_model
from .cost import predict
from .dsl import Aggregation, CompilationError
from .integer import MAX_T_BITS, IntegerPlan, execute_integer, intervals, lower_integer, output_bounds
from .ir import Graph
from .order import lower_networks
from .runtime import execute
from .cost import op_cost

# Power-basis evaluators lose all precision above this degree (measured: degree 31
# gives errors of 1e-3 to 0.4); higher degrees use Horner or Chebyshev.
MAX_POWER_BASIS_DEGREE = 15
#: Monomial-basis evaluation (Horner, Estrin, Paterson-Stockmeyer, as written)
#: of a polynomial whose variable ranges up to M loses precision as M^degree
#: grows: measured errors are about 1e-12 * M^degree (3e-7 for M^d = 8e4, 4e-4
#: for 3e8, wrong values or decryption failures beyond), whatever the order of
#: evaluation, while OpenFHE's Chebyshev series stays at 1e-9. Above this
#: magnitude only Chebyshev evaluation is accepted, unless the polynomial is
#: an approx() interpolant whose own error is larger (see POWER_BASIS_ERROR).
#: Re-synthesised polynomials are evaluated on the centred variable x - c
#: (passes.evaluate), so M is then the half-width of the domain.
MAX_POWER_MAGNITUDE = 2.0**20
#: Measured rounding error of a power-basis evaluation, per unit of M^degree
#: (degree 7 on [0, 16], [0, 64] and [-8, 8]: 6e-13 to 1e-12).
POWER_BASIS_ERROR = 1e-12
SCHEMES = ('ckks', 'bfv', 'bgv')
#: Input precisions tried for BFV/BGV, finest first.
INTEGER_PRECISIONS = (16, 14, 12, 10, 8)
#: CKKS at the last level of a context: only the first 60-bit prime is left, at
#: a scale of about 2^50, and results beyond a few limits decrypt to garbage
#: without an error (measured with OpenFHE 1.5.1 and CrypTFed's parameters):
#:  - values above about 2^16.6 (2^17 at depth 1 up to 2^21 at depth 12);
#:  - plaintext constants above 2^8 added there (2^44 one level earlier),
#:    Chebyshev constant terms included;
#:  - a product by a plaintext constant c of a ciphertext to which a constant k
#:    was added earlier, once |k * c| exceeds about 2^8.6, even when the result
#:    itself is small (the constant's encoding wraps modulo 2^10); this
#:    includes the scale adjustment (c ~ 1) OpenFHE applies to the shallower
#:    operand of an addition between ciphertexts at different levels, and k
#:    carries through products of two ciphertexts, scaled by the other one;
#:  - more generally, a product or a cross-level addition at the last level
#:    whose result exceeds about 2^9 and which involves an added constant
#:    (seen for a product of two ciphertexts at different levels).
#: One spare level raises the limits to about 2^40. A program that can cross
#: one of these limits at its last level gets a spare level.
CKKS_LAST_LEVEL_BITS = 16
CKKS_CONST_ADD_BITS = 7
CKKS_CONST_PRODUCT_BITS = 8
CKKS_SPARE_LEVEL_BITS = 35
#: Candidates predicted within this factor of the cheapest are treated as equally
#: fast (the cost model's median error is ~14%), and the shallowest is chosen:
#: the context depth also sizes every ciphertext the clients encrypt and upload.
COST_TIE = 1.10
#: Shallowest context tried with refreshes (it leaves 8 - 4 = 4 levels between them)
REFRESH_MIN_DEPTH = 8
#: Candidates whose refresh placement is tried at every context depth (the
#: others only at one, to rank them)
REFRESH_SWEEP = 2
#: BFV/BGV: constants rounded by more than this (relative) are reported as a warning.
MAX_CONSTANT_ERROR = 1e-3


def _maximal_polynomials(G, roots):
    """poly_reps and the nodes that are maximal polynomials of one base (roots,
    and arguments whose consumer is a polynomial of another base)."""
    rep = passes.poly_reps(G, roots)
    maximal = set(roots)
    for n in G.topo(roots):
        for a in G.nodes[n][1]:
            if rep.get(a, (None,))[0] != rep[n][0]:
                maximal.add(a)
    return rep, maximal


def _unstable_polynomials(G, roots, domains) -> Tuple[int, int]:
    """How many polynomials of the traced rule are numerically unstable in the
    power basis: (as written, re-synthesised). A polynomial is unstable with
    a degree above MAX_POWER_BASIS_DEGREE, or with powers of its variable
    beyond its magnitude limit: MAX_POWER_MAGNITUDE, or for an approx()
    interpolant the magnitude at which rounding (POWER_BASIS_ERROR per unit)
    reaches the interpolant's own error. The variable ranges over the declared
    domain as written, and over the domain centred on its midpoint once
    re-synthesised (passes.evaluate)."""
    rep, maximal = _maximal_polynomials(G, roots)
    tolerances = passes.base_tolerances(G, roots)
    written = synthesised = 0
    for n in maximal:
        b, cs = rep.get(n, (None, ()))
        if b is None or b == n or b not in domains or not G.enc(n):
            continue
        degree = len(np.trim_zeros(np.asarray(cs, dtype=float), 'b')) - 1
        if not 3 <= degree <= passes.MAX_SYNTH_DEGREE:
            continue
        lo, hi = domains[b]
        limit = max(MAX_POWER_MAGNITUDE, tolerances.get(b, 0.0) / POWER_BASIS_ERROR)
        if degree > MAX_POWER_BASIS_DEGREE:
            written += 1
            synthesised += 1
            continue
        written += max(abs(lo), abs(hi)) ** degree > limit
        synthesised += ((hi - lo) / 2) ** degree > limit
    return written, synthesised


def _node_bounds(G, roots, value_bound: float, model_size: int, domains=None):
    """Value range of every node. Interval arithmetic alone is loose on
    rewritten polynomials (Estrin, Paterson-Stockmeyer), so the output of a
    polynomial of one base with a known range (a node some consumer combines
    with another base) gets that polynomial's exact range."""
    from .dsl import polynomial_range
    from .integer import intervals

    dom = dict(domains or {})
    rep, maximal = _maximal_polynomials(G, roots)
    extra = {}
    for n in maximal:
        b, cs = rep.get(n, (None, ()))
        # (interval arithmetic is already exact on affine functions of the base)
        if b is None or b == n or not G.enc(n) or not 3 <= len(cs) <= passes.MAX_SYNTH_DEGREE + 1:
            continue
        if b in dom:
            lo, hi = dom[b]
        elif G.op(b) == 'var':
            lo, hi = -value_bound, value_bound
        else:
            continue
        extra[n] = polynomial_range(cs, lo, hi)
    return intervals(G, roots, value_bound, model_size, {**extra, **dom})


def _last_level_hazard(G, roots, depth: int, model_size: int, bounds: Callable[[], Dict]) -> bool:
    """Does the CKKS program cross one of the constant limits at its last level
    `depth` (see CKKS_LAST_LEVEL_BITS)? Output values are checked separately,
    on the graph as written, where the declared polynomial ranges apply.

    load[n] bounds the part of n's value that comes from added plaintext
    constants: it scales with constant products and, through a product of two
    ciphertexts, with the other operand's range. bounds() returns the value
    range of every node (see _node_bounds), computed on first use."""
    add_limit = 2.0**CKKS_CONST_ADD_BITS
    prod_limit = 2.0**CKKS_CONST_PRODUCT_BITS
    iv = None
    load = {}
    for n in G.topo(roots):
        op, args, attr = G.nodes[n]
        if not G.enc(n):
            continue
        last = G.depth(n) >= depth
        if op == 'var':
            load[n] = 0.0
        elif op == 'neg':
            load[n] = load[args[0]]
        elif op == 'sumslots':
            load[n] = load[args[0]] * model_size
        elif op == 'add':
            a, b = args
            if G.enc(a) and G.enc(b):
                # OpenFHE brings the shallower operand to the deeper one's level
                # by a product with a plaintext scale factor (about 1)
                if last and any(G.depth(o) < G.depth(n) and load[o] > prod_limit for o in (a, b)):
                    return True
                load[n] = load[a] + load[b]
            else:
                c, x = (a, b) if G.is_const(a) else (b, a)
                if last and abs(G.cval(c)) > add_limit:
                    return True
                load[n] = load[x] + abs(G.cval(c))
        elif op == 'mul':
            a, b = args
            if G.enc(a) and G.enc(b):
                if load[a] == 0.0 and load[b] == 0.0:
                    load[n] = 0.0
                else:
                    if iv is None:
                        iv = bounds()
                    mag = lambda o: max(abs(iv[o][0]), abs(iv[o][1]))
                    load[n] = load[a] * mag(b) + load[b] * mag(a)
            else:
                c, x = (a, b) if G.is_const(a) else (b, a)
                load[n] = load[x] * abs(G.cval(c))
                if last and load[n] > prod_limit:
                    return True
        elif op == 'cheb':
            coeffs = attr[0]
            if last and max(abs(v) for v in coeffs) > add_limit:
                return True
            load[n] = sum(abs(v) for v in coeffs)
        elif op == 'barrier':
            load[n] = load[args[0]]
        elif op == 'refresh':
            load[n] = 0.0  # encrypted afresh: no constant left in the encoding
        elif op == 'pack':
            load[n] = max([load.get(a, abs(G.cval(a)) if G.is_const(a) else 0.0) for a in args]) + abs(attr[0])
        elif op == 'extract':
            load[n] = load[args[0]]
        if not load[n] < float('inf'):
            load[n] = float('inf')
        # The limits above are those measured; the same wrap shows up in other
        # combinations (e.g. a product of two ciphertexts at different levels).
        # Any last-level product or cross-level addition involving added
        # constants whose result can exceed 2^CKKS_CONST_PRODUCT_BITS is
        # treated as unsafe.
        if last and op in ('mul', 'add'):
            ops = [o for o in args if G.enc(o)]
            mixed = op == 'mul' or any(G.depth(o) < G.depth(n) for o in ops)
            if mixed and any(load[o] > 0.0 for o in ops):
                if iv is None:
                    iv = bounds()
                if not max(abs(iv[n][0]), abs(iv[n][1])) <= prod_limit:
                    return True
    return False


def _pick(options):
    """options: tuples (cost, depth, ...). The shallowest among the near-cheapest."""
    if not options:
        return None
    cheapest = min(o[0] for o in options)
    return min((o for o in options if o[0] <= cheapest * COST_TIE), key=lambda o: (o[1], o[0]))


def default_ring_for_depth():
    """Ring dimension OpenFHE picks for each depth with CrypTFed's CKKS settings."""
    from ..fhe.ckks_params import CKKSParameters

    probe = CKKSParameters()
    probe._init_ckks_params()
    probe.configure_ckks(1, ring_dim=None)
    return probe.ring_dim_for_depth


@dataclass
class CompiledAggregation:
    """An aggregation rule compiled for one scheme, client count and model size.

    graph and roots hold the optimised circuit (one root, or a numerator and
    a denominator divided after decryption). depth, ring_dim and counts
    describe its cost, pipeline names the optimisation chosen among
    candidates, and explain() prints a readable report. run_plain() runs the
    circuit with numpy, run_encrypted() on ciphertexts.
    """

    rule_name: str
    graph: Graph
    roots: Tuple[int, ...]
    depth: int
    ring_dim: int
    model_size: int
    num_clients: int
    pipeline: str
    predicted_cost: float
    counts: Dict[str, int]
    uses_global_model: bool
    notes: List[str] = field(default_factory=list)
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    traced_depth: int = 0
    scheme: str = 'ckks'
    plan: Optional[IntegerPlan] = None  # BFV/BGV: the fixed-point integer program
    plaintext_bits: int = 0  # BFV/BGV: size of the plaintext modulus
    value_bound: float = 0.0  # bound on every encrypted input (BFV/BGV: enforced)
    output_bound: float = 0.0  # bound on |every output| implied by value_bound
    range_levels: int = 0  # CKKS: spare level for large values at the last level
    refresh_depth: int = 0  # CKKS: context depth the refreshes were placed for
    # CKKS: depth any circuit computing the rule needs (see certificate), the
    # rule's degree in the encrypted inputs, and this circuit's depth counted
    # through refreshes
    depth_bound: int = 0
    degree: int = 0
    total_depth: int = 0

    @property
    def depth_optimal(self) -> bool:
        """True if no circuit computing the rule (with the same polynomial
        approximations) is shallower: the depth meets the certified bound."""
        return self.plan is None and self.total_depth == self.depth_bound

    @property
    def context_depth(self) -> int:
        """Multiplicative depth of the context the program needs."""
        return max(self.depth + self.range_levels, self.refresh_depth)

    @property
    def needs_refresh(self) -> bool:
        """True if the circuit is deeper than one context and refreshes ciphertexts."""
        return self.counts.get('refresh', 0) > 0

    @property
    def precision_bits(self) -> int:
        """BFV/BGV: inputs are quantized to multiples of 2^-precision_bits."""
        return self.plan.leaf_bits if self.plan else 0

    @property
    def uses_slot_sums(self) -> bool:
        """True if the circuit sums slots (norms, dot products): it needs EvalSum keys."""
        return self.counts.get('sums', 0) > 0

    def output_divisors(self, input_scale: float = 1.0):
        """How the decryption parties turn decoded outputs into the model.

        Returns (model_divisor, denominator_factor): the decoded model is divided
        by model_divisor, or, with divide_at_decryption, by decoded_denominator *
        denominator_factor. input_scale is the manager's quantization scale (the
        decoder already divides by it). CKKS needs no correction: (1, 1).
        """
        if self.plan is None:
            return 1.0, 1.0
        s_model = self.plan.scales[0]
        if self.has_divisor:
            return 1.0, float(s_model) / float(self.plan.scales[1])
        return float(s_model) / input_scale, 1.0

    @property
    def has_divisor(self) -> bool:
        """True if the result is a numerator divided by a decrypted denominator."""
        return len(self.roots) == 2

    @property
    def chunks(self) -> int:
        """Number of ciphertexts per model vector."""
        slots = self.ring_dim if self.plan is not None else self.ring_dim // 2
        return max(1, math.ceil(self.model_size / slots))

    def leaf_names(self) -> List[str]:
        """Names of the circuit's inputs (client updates, metrics, global model)."""
        return sorted({self.graph.attr(n)[0] for n in self.graph.topo(self.roots) if self.graph.op(n) == 'var'})

    def run_encrypted(
        self,
        cc: Any,
        slot_count: int,
        bindings: Dict[str, Any],
        refresh=None,
        backend: Any = None,
        public_key: Any = None,
    ):
        """Evaluate with OpenFHE. Returns (model_chunks, divisor_ciphertext_or_None, stats).

        refresh: ciphertexts -> refreshed ciphertexts (threshold CKKS, see
        ThresholdChannel.refresh), needed when needs_refresh.
        backend: a cryptfed.compiler.gpu.GPUBackend to run a CKKS program on a
        GPU (public_key is then the context's public key); BFV/BGV programs
        always run on the CPU."""
        if self.plan is not None:
            outputs, stats = execute_integer(self.plan, bindings, cc, slot_count)
        elif backend is not None:
            outputs, stats = backend.execute(
                self.graph, self.roots, bindings, cc, public_key, slot_count, refresh=refresh
            )
        else:
            outputs, stats = execute(self.graph, self.roots, bindings, cc, slot_count, refresh=refresh)
        model = outputs[0] if isinstance(outputs[0], list) else [outputs[0]]
        return model, (outputs[1] if self.has_divisor else None), stats

    def run_plain(self, bindings: Dict[str, Any]):
        """Evaluate with numpy (no encryption). Returns (model_vector, divisor_or_None)."""
        out = self.graph.eval_plain(self.roots, bindings)
        return np.asarray(out[0], dtype=np.float64), (float(out[1]) if self.has_divisor else None)

    def explain(self) -> str:
        """Human-readable report: depth, ring, operation counts, chosen pipeline and notes."""
        c = self.counts
        lines = [
            f"Aggregation '{self.rule_name}' for {self.num_clients} clients, {self.model_size} parameters "
            f"({self.scheme.upper()})",
            f"  chosen pipeline : {self.pipeline}",
            (
                f"  depth           : {self.depth} ({self.plan.depth} from ciphertext products, "
                f"{self.depth - self.plan.depth} for noise)"
                if self.plan is not None
                else f"  depth           : {self.depth} (as written: {self.traced_depth})"
                + (f", context depth {self.refresh_depth} with refreshes" if self.refresh_depth else '')
                + (
                    f" + {self.range_levels} spare level (CKKS range: outputs up to {self.output_bound:.3g}"
                    f", or large constants at the last level)"
                    if self.range_levels
                    else ''
                )
            ),
            f"  ring dimension  : {self.ring_dim} ({self.chunks} ciphertexts per model)",
        ]
        if self.plan is None:
            lines.append(
                f"  depth bound     : {self.depth_bound} for degree {self.degree} in the encrypted inputs: "
                + (
                    "depth-optimal"
                    if self.depth_optimal
                    else f"{self.total_depth - self.depth_bound} level(s) above"
                    + (f" (depth {self.total_depth} through refreshes)" if self.refresh_depth else '')
                )
            )
        lines += [
            f"  operations      : {c['ctct']} ct*ct, {c['ptct']} pt*ct, {c['sums']} slot sums"
            + (f", {c['cheb']} Chebyshev series" if c.get('cheb') else '')
            + (
                f", {c['refresh']} refreshes in {c['refresh_rounds']} rounds with the key holders"
                if c.get('refresh')
                else ''
            ),
            f"  predicted cost  : {self.predicted_cost / 1000:.2f} (relative, ~seconds on 8 cores)",
        ]
        if self.plan is not None:
            p = self.plan
            lines.append(
                f"  fixed point     : inputs in [-{self.value_bound:g}, {self.value_bound:g}] at "
                f"2^-{p.leaf_bits}, constants "
                + ("exact" if p.max_const_error == 0 else f"rounded (rel. error <= {p.max_const_error:.1e})")
                + f", plaintext modulus {self.plaintext_bits} bits "
                f"(outputs need {p.out_bits})"
            )
        if self.has_divisor:
            lines.append("  output          : model / encrypted scalar, divided after decryption")
        lines += [f"  note            : {n}" for n in self.notes]
        lines.append("  candidates (depth, ring, cost):")
        ranked = sorted(self.candidates, key=lambda x: (not x['feasible'], x['cost']))
        if len(ranked) > 10:
            lines.append(f"    ({len(ranked)} tried, the 10 best shown)")
        for cand in ranked[:10]:
            flag = '' if cand['feasible'] else '  [' + cand.get('reason', 'exceeds the context depth') + ']'
            if cand.get('unsafe'):
                flag = '  [skipped: power basis unstable at this degree or domain]'
            lines.append(
                f"    {cand['pipeline']:<32} {cand['depth']:>3} {cand['ring']:>7} " f"{cand['cost'] / 1000:>8.2f}{flag}"
            )
        return '\n'.join(lines)


def _candidates(G, roots, methods=('estrin', 'ps', 'cheb', 'horner')):
    domains = passes.base_domains(G, roots)
    out = [('as written', roots, [])]
    folded = passes.fold(G, roots)
    out.append(('fold+balance', passes.balance(G, folded), []))
    for m in methods:
        r1, info1 = passes.polysynth(G, roots, m, domains)
        if info1:
            out.append((f'poly[{m}]+fold+balance', passes.balance(G, passes.fold(G, r1)), info1))
        r2, info2 = passes.polysynth(G, folded, m, domains)
        if info2:
            out.append((f'fold+poly[{m}]+balance', passes.balance(G, r2), info2))
    return out


def compile_aggregation(
    rule: Aggregation,
    num_clients: int,
    model_size: int,
    *,
    scheme: str = 'ckks',
    weights=None,
    client_ids=None,
    metric_values=None,
    ring_for_depth: Optional[Callable[..., int]] = None,
    context_depth: Optional[int] = None,
    ring_dim: Optional[int] = None,
    max_depth: int = 30,
    plaintext_bits: Optional[int] = None,
    precision_bits: Optional[int] = None,
    max_plaintext_bits: Optional[int] = None,
    noise_budget_bits: Optional[float] = None,
    pipeline: Optional[str] = None,
    refresh: Union[bool, int] = False,
) -> CompiledAggregation:
    """Trace `rule` for `num_clients` clients and pick the cheapest optimised graph.

    scheme: 'ckks' (approximate arithmetic, polynomials, any depth) or 'bfv' /
    'bgv' (exact fixed-point arithmetic, see cryptfed.compiler.integer).

    Before a session (no context yet) every candidate is costed at the ring OpenFHE
    would choose for its depth. Inside a session pass the context's parameters
    (context_depth and ring_dim; for BFV/BGV also plaintext_bits and
    precision_bits): candidates that do not fit the context are rejected.
    max_plaintext_bits (BFV/BGV, before a session) caps the plaintext modulus
    below the scheme's maximum, e.g. to keep spare bits for later rounds.
    noise_budget_bits and pipeline (BFV/BGV, inside a session): the noise the
    context was verified for (see CompiledAggregator.prepare) and the graph
    structure it was verified with; a round's program must stay within both.

    ring_for_depth: depth -> ring dimension for CKKS, (depth, plaintext_bits) ->
    ring dimension for BFV/BGV. The default asks OpenFHE.

    refresh (CKKS): the key holders can refresh ciphertexts interactively
    (an int: the number of key shares, which sets the cost of a refresh)
    (threshold CKKS). Candidates may then run in a context shallower than their
    depth, with refreshes placed by passes.place_refresh, and are costed
    against the ones that need no refresh.
    """
    if not isinstance(rule, Aggregation):
        raise TypeError("rule must be an Aggregation (decorate the function with @aggregation).")
    if int(num_clients) < 1:
        raise ValueError(f"num_clients must be at least 1, got {num_clients}.")
    if int(model_size) < 1:
        raise ValueError(f"model_size must be at least 1, got {model_size}.")
    scheme = scheme.lower().replace('threshold_', '')
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'; expected one of {SCHEMES}.")
    tracer, roots = rule.trace(num_clients, model_size, weights, client_ids, metric_values)
    G = tracer.G
    if not all(G.enc(r) for r in roots):
        raise CompilationError("The returned model does not depend on any encrypted input.")
    roots = passes.balance_sums(G, roots)
    roots, network_notes = lower_networks(G, roots)
    tracer.notes.extend(network_notes)
    # Bounds on the outputs, on the graph as written (where the ranges declared
    # with poly/approx are attached); every candidate computes the same values.
    bounds = output_bounds(G, roots, rule.value_bound, model_size)
    comparisons = compare.has_comparisons(G, roots)
    if comparisons and scheme != 'ckks':
        raise CompilationError(
            f"Comparisons (minimum, maximum, clip, absolute, sign) need CKKS: {scheme.upper()} would need a "
            f"small plaintext modulus for them, and the rest of the rule needs a large one. Use scheme='ckks'."
        )
    if scheme != 'ckks':
        return _compile_integer(
            rule,
            tracer,
            roots,
            scheme,
            num_clients,
            model_size,
            ring_for_depth,
            context_depth,
            ring_dim,
            plaintext_bits,
            precision_bits,
            max_plaintext_bits,
            bounds,
            noise_budget_bits,
            pipeline,
        )
    ring_for_depth = ring_for_depth or default_ring_for_depth()
    refresh_shares = (
        refresh
        if isinstance(refresh, int) and not isinstance(refresh, bool) and refresh > 1
        else cost_model.REFRESH_BASE_SHARES
    )
    if comparisons:
        # Each way of evaluating |x| gives its own graph; all are candidates.
        ranges = intervals(G, roots, rule.value_bound, model_size, passes.base_domains(G, roots))
        uses_abs = any(G.op(n) == 'abs' for n in G.topo(roots))
        lowerings = [
            (m, *compare.lower(G, roots, m, ranges)) for m in (compare.METHODS if uses_abs else compare.METHODS[:1])
        ]
    else:
        lowerings = [(None, roots, [])]
    domains = {}
    for _, r, _ in lowerings:
        domains.update(passes.base_domains(G, r))
    traced_depth = max(G.depth(r) for r in lowerings[0][1])
    bound = max(bounds)
    large_outputs = not bound <= 2.0**CKKS_LAST_LEVEL_BITS
    extra_notes = []
    if not bound <= 2.0**CKKS_SPARE_LEVEL_BITS:
        extra_notes.append(
            f"WARNING: for inputs up to value_bound={rule.value_bound:g} the outputs can reach "
            f"{bound:.3g}, beyond what CKKS decrypts correctly (~2^{CKKS_SPARE_LEVEL_BITS + 1} "
            f"with a spare level). Normalise the rule (e.g. divide sample counts by "
            f"r.total_weight) or lower value_bound if the inputs are smaller."
        )
    limit = context_depth if context_depth is not None else max_depth

    candidates = []
    for method, lowered, cmp_notes in lowerings:
        # Polynomials that must be evaluated as Chebyshev series (one per instance).
        unstable = _unstable_polynomials(G, lowered, passes.base_domains(G, lowered))
        prefix = f'cmp[{method}] ' if method else ''
        for name, r, info in _candidates(G, lowered):
            candidates.append((prefix + name, passes.integer_products(G, r), info, unstable, cmp_notes))
    cache: Dict[int, Any] = {}

    def node_bounds(roots=None):
        # A node's range does not depend on the candidate: compute them once
        # (and for the nodes a refresh placement adds, when first needed).
        if not cache:
            every = tuple(dict.fromkeys(x for _, r, _, _, _ in candidates for x in r))
            cache.update(_node_bounds(G, every, rule.value_bound, model_size, domains))
        if roots is not None and any(x not in cache for x in roots):
            cache.update(_node_bounds(G, tuple(roots), rule.value_bound, model_size, domains))
        return cache

    if context_depth is not None:
        refresh_depths = [context_depth]
    else:
        refresh_depths = sorted(set(range(REFRESH_MIN_DEPTH, max_depth + 1, 2)) | {max_depth})

    def search(allow_spare):
        rows, options = [], []

        def consider(name, r, info, unsafe, cmp_notes, ctx=None):
            D = max(G.depth(x) for x in r)
            spare = int(
                allow_spare and (large_outputs or _last_level_hazard(G, r, D, model_size, lambda: node_bounds(r)))
            )
            C = max(D + spare, ctx or 0)
            feasible = not unsafe and C <= limit
            try:
                if not feasible and ring_dim is None:
                    raise ValueError  # (rings of very deep contexts are slow to look up)
                N = ring_dim or ring_for_depth(max(C, 1))
                cost = predict(
                    G,
                    r,
                    N,
                    model_size,
                    context_depth if context_depth is not None else C,
                    refresh_shares=refresh_shares,
                )
            except ValueError:
                N, cost, feasible = 0, float('inf'), False
            rows.append(dict(pipeline=name, depth=D, ring=N, cost=cost, feasible=feasible, unsafe=unsafe))
            if feasible:
                options.append((cost, C, N, name, r, info, C - D, cmp_notes, C if ctx else 0))

        seen, deep = set(), []
        for name, r, info, unstable, cmp_notes in candidates:
            if tuple(r) in seen:
                continue  # the same graph, reached by another pipeline
            seen.add(tuple(r))
            D = max(G.depth(x) for x in r)
            # Every polynomial unstable as written must be re-synthesised, and
            # those unstable even centred must become Chebyshev series.
            unsafe = (
                any(p['degree'] > MAX_POWER_BASIS_DEGREE and p['method'] in ('estrin', 'ps') for p in info)
                or len(info) < unstable[0]
                or sum(p['method'] == 'cheb' for p in info) < unstable[1]
            )
            consider(name, r, info, unsafe, cmp_notes)
            if refresh and not unsafe:
                deep.append((name, r, info, cmp_notes, D))

        def with_refresh(cand, depths):
            name, r, info, cmp_notes, D = cand
            for ctx in depths:
                if D + 1 <= ctx:
                    continue  # fits without refreshing (spare level included)
                r2 = passes.place_refresh(G, r, ctx)
                if r2 is not None:
                    consider(f"{name} +refresh@{ctx}", r2, info, False, cmp_notes, ctx)

        if len(refresh_depths) == 1 or len(deep) <= REFRESH_SWEEP:
            for cand in deep:
                with_refresh(cand, refresh_depths)
        else:
            # Graphs with comparisons have thousands of nodes: rank every
            # candidate at one context depth, then sweep the depths for the best.
            probe = refresh_depths[len(refresh_depths) // 3]
            ranked = []
            for cand in deep:
                before = len(options)
                with_refresh(cand, [probe])
                ranked.append((min((o[0] for o in options[before:]), default=float('inf')), len(ranked)))
            for _, i in sorted(ranked)[:REFRESH_SWEEP]:
                with_refresh(deep[i], [d for d in refresh_depths if d != probe])
        return rows, _pick(options)

    rows, best = search(True)
    if best is None and context_depth is not None and search(False)[1] is not None:
        # Inside a session whose context fits this round's program only
        # without the spare level it needs: the result would be garbage.
        raise CompilationError(
            f"This round's program needs a spare CKKS level that the session's context (depth "
            f"{context_depth}) lacks: with this round's weights and metrics its outputs can reach "
            f"{bound:.3g}, or it applies large constants at the last level, and CKKS would decrypt the "
            f"result incorrectly. The context was sized for the values seen at setup; keep plaintext "
            f"metrics and weights on the scale they had there (e.g. normalise them), or lower value_bound "
            f"if the inputs are smaller."
        )
    if best is None:
        need = min((r['depth'] for r in rows if not r['unsafe']), default=None)
        if need is None:
            raise CompilationError(
                "Every evaluation of the rule's polynomials is numerically unstable under "
                "CKKS: declare a domain for them (poly(..., domain=...) or approx)."
            )
        hint = (
            ''
            if refresh
            else (
                " Threshold CKKS (fhe_scheme='threshold_ckks') can refresh ciphertexts "
                "with the key holders and run deeper rules."
            )
        )
        raise CompilationError(
            f"The rule needs multiplicative depth {need}, more than the " f"{limit} available.{hint}"
        )
    cost, _, N, name, r, info, range_levels, cmp_notes, refresh_depth = best
    D = max(G.depth(x) for x in r)
    cert = certificate.certify(G, r)
    raw_notes = (
        list(tracer.notes)
        + list(cmp_notes)
        + [f"polynomial of degree {p['degree']} evaluated with {p['method']}" for p in info]
        + extra_notes
    )
    if refresh_depth:
        raw_notes.append(
            f"context depth {refresh_depth}: values are refreshed with the key holders "
            f"when {passes.REFRESH_SPARE_LEVELS} levels are left; each refresh adds an "
            f"absolute error of about 2e-6"
        )
    notes = []
    for note in dict.fromkeys(raw_notes):
        k = raw_notes.count(note)
        notes.append(note + (f" (x{k})" if k > 1 else ''))
    return CompiledAggregation(
        rule_name=rule.name,
        graph=G,
        roots=tuple(r),
        depth=D,
        ring_dim=N,
        model_size=model_size,
        num_clients=num_clients,
        pipeline=name,
        predicted_cost=cost,
        counts=G.counts(tuple(r), max(1, math.ceil(model_size / (N // 2)))),
        uses_global_model=tracer.uses_global_model,
        notes=notes,
        candidates=rows,
        traced_depth=traced_depth,
        value_bound=float(rule.value_bound),
        output_bound=bound,
        range_levels=range_levels if not refresh_depth else 0,
        refresh_depth=refresh_depth,
        depth_bound=cert['bound'],
        degree=cert['degree'],
        total_depth=cert['depth'],
    )


# ------------------------------------------------------------------ BFV / BGV
def default_integer_ring(scheme: str):
    """(depth, plaintext_bits) -> ring dimension OpenFHE picks (single-key parameters)."""
    from ..fhe import BFVManager, BGVManager

    manager = BGVManager() if scheme == 'bgv' else BFVManager()
    return manager.ring_dim_for


def integer_cost(plan: IntegerPlan, ring_dim: int, depth: int, model_size: int) -> float:
    """Relative cost with the CKKS weights: every operation on depth+1 limbs."""
    chunks = max(1, math.ceil(model_size / ring_dim))
    limbs = depth + 1
    total = 0.0
    for kind, _args, _, shape in plan.ops:
        k = chunks if shape == 'vec' else 1
        if kind == 'mul':
            total += k * (op_cost('ctct', ring_dim, limbs) + op_cost('relin', ring_dim, limbs))
        elif kind == 'mulc':
            total += k * op_cost('ptct', ring_dim, limbs)
        elif kind in ('add', 'addc', 'neg'):
            total += k * op_cost('add', ring_dim, limbs)
        elif kind == 'sum':
            total += math.log2(ring_dim) * op_cost('rot', ring_dim, limbs)
    return total


def _compile_integer(
    rule,
    tracer,
    roots,
    scheme,
    num_clients,
    model_size,
    ring_for,
    context_depth,
    ring_dim,
    plaintext_bits,
    precision_bits,
    max_plaintext_bits=None,
    bounds=None,
    noise_budget_bits=None,
    pipeline=None,
):
    G = tracer.G
    for n in G.topo(roots):
        if G.op(n) == 'cheb':
            raise CompilationError("Chebyshev series need CKKS.")
    ring_for = ring_for or default_integer_ring(scheme)
    in_session = plaintext_bits is not None
    cap = plaintext_bits if in_session else min(MAX_T_BITS[scheme], max_plaintext_bits or 99)
    bound = float(rule.value_bound)
    precisions = (
        [precision_bits]
        if precision_bits
        else ([rule.precision_bits] if rule.precision_bits else list(INTEGER_PRECISIONS))
    )
    graphs = _candidates(G, roots, methods=('estrin', 'ps', 'horner'))
    if pipeline is not None:
        graphs = [g for g in graphs if g[0] == pipeline.split(' [')[0]] or graphs

    rows, best, smallest = [], None, None
    for bits in precisions:
        options = []
        for name, r, info in graphs:
            for mode in ('exact', 'binary'):
                label = f"{name} [{mode}, 2^-{bits}]"
                try:
                    plan = lower_integer(
                        G,
                        r,
                        mode=mode,
                        leaf_bits=bits,
                        precision_bits=bits,
                        value_bound=bound,
                        model_size=model_size,
                        out_bounds=bounds,
                    )
                except CompilationError as e:
                    rows.append(dict(pipeline=label, depth=0, ring=0, cost=float('inf'), feasible=False, reason=str(e)))
                    continue
                tb = plaintext_bits if in_session else plan.t_bits()
                # Before a session: the noise model's estimate (prepare() then
                # verifies it on a real context). Inside one: the context's depth,
                # if the products fit it and the noise stays within what was verified.
                verified = in_session and noise_budget_bits is not None
                C = context_depth if verified else plan.context_depth(tb, scheme)
                if smallest is None or plan.t_bits() < smallest[0]:
                    smallest = (plan.t_bits(), bits)
                row = dict(pipeline=label, depth=C, ring=0, cost=float('inf'), feasible=False)
                rows.append(row)
                if plan.t_bits() > cap:
                    row['reason'] = f"needs a {plan.t_bits()}-bit plaintext modulus, max {cap}"
                    continue
                if verified and plan.depth + (scheme == 'bgv') > context_depth:
                    row['reason'] = f"needs depth {plan.depth + (scheme == 'bgv')}, context has {context_depth}"
                    continue
                if verified and plan.noise_bits > noise_budget_bits:
                    row['reason'] = (
                        f"{plan.noise_bits:.0f} bits of noise, the context was verified for " f"{noise_budget_bits:.0f}"
                    )
                    continue
                if in_session and C > context_depth:
                    row['reason'] = f"needs depth {C}, context has {context_depth}"
                    continue
                try:
                    N = ring_dim or ring_for(C, tb)
                except (RuntimeError, ValueError) as e:
                    row['reason'] = str(e)
                    continue
                row.update(ring=N, cost=integer_cost(plan, N, context_depth or C, model_size), feasible=True)
                options.append((row['cost'], C, N, tb, label, r, info, plan))
        best = _pick(options)
        if best is not None:
            break
    if best is None and in_session:
        other = [row['reason'] for row in rows if 'reason' in row and 'plaintext modulus' not in row['reason']]
        if other:
            raise CompilationError(
                f"This round's program does not fit the session's {scheme.upper()} context "
                f"({other[0]}): its sample counts or plaintext metrics differ too much from "
                f"those the context was sized for."
            )
    if best is None:
        need = f" (the smallest needs {smallest[0]} bits at precision 2^-{smallest[1]})" if smallest else ''
        raise CompilationError(
            f"The rule does not fit {scheme.upper()}: its outputs need a plaintext modulus larger than "
            f"{cap} bits{need}. BFV/BGV have no rescaling, so every product multiplies the fixed-point "
            f"scales. Lower @aggregation(value_bound=...), lower precision_bits, or use CKKS."
        )
    cost, C, N, tb, name, r, info, plan = best
    raw_notes = list(tracer.notes) + [f"polynomial of degree {p['degree']} evaluated with {p['method']}" for p in info]
    if plan.max_const_error > MAX_CONSTANT_ERROR:
        raw_notes.append(
            f"WARNING: constants are rounded by up to {100 * plan.max_const_error:.2g}% to fit "
            f"the plaintext modulus; lower value_bound or use CKKS for exact weights."
        )
    notes = []
    for note in dict.fromkeys(raw_notes):
        k = raw_notes.count(note)
        notes.append(note + (f" (x{k})" if k > 1 else ''))
    chunks = max(1, math.ceil(model_size / N))
    counts = dict(ctct=0, ptct=0, add=0, sums=0, cheb=0)
    for kind, _, _, shape in plan.ops:
        key = dict(mul='ctct', mulc='ptct', add='add', addc='add', neg='add', sum='sums').get(kind)
        if key:
            counts[key] += chunks if (shape == 'vec' and kind != 'sum') else 1
    return CompiledAggregation(
        rule_name=rule.name,
        graph=G,
        roots=tuple(r),
        depth=C,
        ring_dim=N,
        model_size=model_size,
        num_clients=num_clients,
        pipeline=name,
        predicted_cost=cost,
        counts=counts,
        uses_global_model=tracer.uses_global_model,
        notes=notes,
        candidates=rows,
        traced_depth=max(G.depth(x) for x in roots),
        scheme=scheme,
        plan=plan,
        plaintext_bits=tb,
        value_bound=bound,
        output_bound=max(bounds) if bounds else 0.0,
    )
