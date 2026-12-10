"""Compile an Aggregation into an optimised, executable graph (CKKS, BFV or BGV)."""
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import passes
from .cost import predict
from .dsl import Aggregation, CompilationError
from .integer import MAX_T_BITS, IntegerPlan, execute_integer, lower_integer
from .ir import Graph
from .runtime import execute
from .cost import op_cost

# Power-basis evaluators lose all precision above this degree (measured: degree 31
# gives errors of 1e-3 to 0.4); higher degrees use Horner or Chebyshev.
MAX_POWER_BASIS_DEGREE = 15
SCHEMES = ('ckks', 'bfv', 'bgv')
#: Input precisions tried for BFV/BGV, finest first.
INTEGER_PRECISIONS = (16, 14, 12, 10, 8)


def default_ring_for_depth():
    """Ring dimension OpenFHE picks for each depth with CrypTFed's CKKS settings."""
    from ..fhe.ckks_params import CKKSParameters

    probe = CKKSParameters()
    probe._init_ckks_params()
    probe.configure_ckks(1, ring_dim=None)
    return probe.ring_dim_for_depth


@dataclass
class CompiledAggregation:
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
    plan: Optional[IntegerPlan] = None      # BFV/BGV: the fixed-point integer program
    plaintext_bits: int = 0                 # BFV/BGV: size of the plaintext modulus
    value_bound: float = 0.0                # BFV/BGV: bound on every encrypted input

    @property
    def precision_bits(self) -> int:
        """BFV/BGV: inputs are quantized to multiples of 2^-precision_bits."""
        return self.plan.leaf_bits if self.plan else 0

    @property
    def uses_slot_sums(self) -> bool:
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
        return len(self.roots) == 2

    @property
    def chunks(self) -> int:
        slots = self.ring_dim if self.plan is not None else self.ring_dim // 2
        return max(1, math.ceil(self.model_size / slots))

    def leaf_names(self) -> List[str]:
        return sorted({self.graph.attr(n)[0] for n in self.graph.topo(self.roots) if self.graph.op(n) == 'var'})

    def run_encrypted(self, cc: Any, slot_count: int, bindings: Dict[str, Any]):
        """Evaluate with OpenFHE. Returns (model_chunks, divisor_ciphertext_or_None, stats)."""
        if self.plan is not None:
            outputs, stats = execute_integer(self.plan, bindings, cc, slot_count)
        else:
            outputs, stats = execute(self.graph, self.roots, bindings, cc, slot_count)
        model = outputs[0] if isinstance(outputs[0], list) else [outputs[0]]
        return model, (outputs[1] if self.has_divisor else None), stats

    def run_plain(self, bindings: Dict[str, Any]):
        """Evaluate with numpy (no encryption). Returns (model_vector, divisor_or_None)."""
        out = self.graph.eval_plain(self.roots, bindings)
        return np.asarray(out[0], dtype=np.float64), (float(out[1]) if self.has_divisor else None)

    def explain(self) -> str:
        c = self.counts
        lines = [
            f"Aggregation '{self.rule_name}' for {self.num_clients} clients, {self.model_size} parameters "
            f"({self.scheme.upper()})",
            f"  chosen pipeline : {self.pipeline}",
            (f"  depth           : {self.depth} ({self.plan.depth} from ciphertext products, "
             f"{self.depth - self.plan.depth} for noise)" if self.plan is not None else
             f"  depth           : {self.depth} (as written: {self.traced_depth})"),
            f"  ring dimension  : {self.ring_dim} ({self.chunks} ciphertexts per model)",
            f"  operations      : {c['ctct']} ct*ct, {c['ptct']} pt*ct, {c['sums']} slot sums"
            + (f", {c['cheb']} Chebyshev series" if c.get('cheb') else ''),
            f"  predicted cost  : {self.predicted_cost / 1000:.2f} (relative, ~seconds on 8 cores)",
        ]
        if self.plan is not None:
            p = self.plan
            lines.append(f"  fixed point     : inputs in [-{self.value_bound:g}, {self.value_bound:g}] at "
                         f"2^-{p.leaf_bits}, constants "
                         + ("exact" if p.max_const_error == 0 else f"rounded (rel. error <= {p.max_const_error:.1e})")
                         + f", plaintext modulus {self.plaintext_bits} bits "
                         f"(outputs need {p.out_bits})")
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
                flag = '  [skipped: power basis above degree %d]' % MAX_POWER_BASIS_DEGREE
            lines.append(f"    {cand['pipeline']:<32} {cand['depth']:>3} {cand['ring']:>7} "
                         f"{cand['cost'] / 1000:>8.2f}{flag}")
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


def compile_aggregation(rule: Aggregation, num_clients: int, model_size: int, *,
                        scheme: str = 'ckks', weights=None, client_ids=None, metric_values=None,
                        ring_for_depth: Optional[Callable[..., int]] = None,
                        context_depth: Optional[int] = None, ring_dim: Optional[int] = None,
                        max_depth: int = 30, plaintext_bits: Optional[int] = None,
                        precision_bits: Optional[int] = None,
                        max_plaintext_bits: Optional[int] = None) -> CompiledAggregation:
    """Trace `rule` for `num_clients` clients and pick the cheapest optimised graph.

    scheme: 'ckks' (approximate arithmetic, polynomials, any depth) or 'bfv' /
    'bgv' (exact fixed-point arithmetic, see cryptfed.compiler.integer).

    Before a session (no context yet) every candidate is costed at the ring OpenFHE
    would choose for its depth. Inside a session pass the context's parameters
    (context_depth and ring_dim; for BFV/BGV also plaintext_bits and
    precision_bits): candidates that do not fit the context are rejected.
    max_plaintext_bits (BFV/BGV, before a session) caps the plaintext modulus
    below the scheme's maximum, e.g. to keep spare bits for later rounds.

    ring_for_depth: depth -> ring dimension for CKKS, (depth, plaintext_bits) ->
    ring dimension for BFV/BGV. The default asks OpenFHE.
    """
    if not isinstance(rule, Aggregation):
        raise TypeError("rule must be an Aggregation (decorate the function with @aggregation).")
    scheme = scheme.lower().replace('threshold_', '')
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown scheme '{scheme}'; expected one of {SCHEMES}.")
    tracer, roots = rule.trace(num_clients, model_size, weights, client_ids, metric_values)
    G = tracer.G
    if not all(G.enc(r) for r in roots):
        raise CompilationError("The returned model does not depend on any encrypted input.")
    if scheme != 'ckks':
        return _compile_integer(rule, tracer, roots, scheme, num_clients, model_size, ring_for_depth,
                                context_depth, ring_dim, plaintext_bits, precision_bits, max_plaintext_bits)
    ring_for_depth = ring_for_depth or default_ring_for_depth()
    traced_depth = max(G.depth(r) for r in roots)

    rows, best = [], None
    for name, r, info in _candidates(G, roots):
        D = max(G.depth(x) for x in r)
        unsafe = any(p['degree'] > MAX_POWER_BASIS_DEGREE and p['method'] in ('estrin', 'ps') for p in info)
        feasible = not unsafe and D <= (context_depth if context_depth is not None else max_depth)
        try:
            N = ring_dim or ring_for_depth(max(D, 1))
            cost = predict(G, r, N, model_size, context_depth)
        except ValueError:
            N, cost, feasible = 0, float('inf'), False
        rows.append(dict(pipeline=name, depth=D, ring=N, cost=cost, feasible=feasible, unsafe=unsafe))
        if feasible and (best is None or (cost, D) < (best[0], best[1])):
            best = (cost, D, N, name, r, info)
    if best is None:
        need = min(r['depth'] for r in rows if not r['unsafe'])
        raise CompilationError(f"The rule needs multiplicative depth {need}, more than the "
                               f"{context_depth if context_depth is not None else max_depth} available.")
    cost, D, N, name, r, info = best
    raw_notes = list(tracer.notes) + [f"polynomial of degree {p['degree']} evaluated with {p['method']}"
                                      for p in info]
    notes = []
    for note in dict.fromkeys(raw_notes):
        k = raw_notes.count(note)
        notes.append(note + (f" (x{k})" if k > 1 else ''))
    return CompiledAggregation(
        rule_name=rule.name, graph=G, roots=tuple(r), depth=D, ring_dim=N, model_size=model_size,
        num_clients=num_clients, pipeline=name, predicted_cost=cost,
        counts=G.counts(tuple(r), max(1, math.ceil(model_size / (N // 2)))),
        uses_global_model=tracer.uses_global_model, notes=notes, candidates=rows,
        traced_depth=traced_depth)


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
    for kind, args, _, shape in plan.ops:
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


def _compile_integer(rule, tracer, roots, scheme, num_clients, model_size, ring_for, context_depth,
                     ring_dim, plaintext_bits, precision_bits, max_plaintext_bits=None):
    G = tracer.G
    for n in G.topo(roots):
        if G.op(n) == 'cheb':
            raise CompilationError("Chebyshev series need CKKS.")
    ring_for = ring_for or default_integer_ring(scheme)
    in_session = plaintext_bits is not None
    cap = plaintext_bits if in_session else min(MAX_T_BITS[scheme], max_plaintext_bits or 99)
    bound = float(rule.value_bound)
    precisions = [precision_bits] if precision_bits else (
        [rule.precision_bits] if rule.precision_bits else list(INTEGER_PRECISIONS))
    graphs = _candidates(G, roots, methods=('estrin', 'ps', 'horner'))

    rows, best, smallest = [], None, None
    for bits in precisions:
        for name, r, info in graphs:
            for mode in ('exact', 'binary'):
                label = f"{name} [{mode}, 2^-{bits}]"
                try:
                    plan = lower_integer(G, r, mode=mode, leaf_bits=bits, precision_bits=max(bits, 12),
                                         value_bound=bound, model_size=model_size)
                except CompilationError as e:
                    rows.append(dict(pipeline=label, depth=0, ring=0, cost=float('inf'), feasible=False,
                                     reason=str(e)))
                    continue
                tb = plaintext_bits if in_session else plan.t_bits()
                C = plan.context_depth(tb, scheme)
                if smallest is None or plan.t_bits() < smallest[0]:
                    smallest = (plan.t_bits(), bits)
                row = dict(pipeline=label, depth=C, ring=0, cost=float('inf'), feasible=False)
                rows.append(row)
                if plan.t_bits() > cap:
                    row['reason'] = f"needs a {plan.t_bits()}-bit plaintext modulus, max {cap}"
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
                if best is None or (row['cost'], C) < (best[0], best[1]):
                    best = (row['cost'], C, N, tb, label, r, info, plan)
        if best is not None:
            break
    if best is None:
        need = f" (the smallest needs {smallest[0]} bits at precision 2^-{smallest[1]})" if smallest else ''
        raise CompilationError(
            f"The rule does not fit {scheme.upper()}: its outputs need a plaintext modulus larger than "
            f"{cap} bits{need}. BFV/BGV have no rescaling, so every product multiplies the fixed-point "
            f"scales. Lower @aggregation(value_bound=...), lower precision_bits, or use CKKS.")
    cost, C, N, tb, name, r, info, plan = best
    raw_notes = list(tracer.notes) + [f"polynomial of degree {p['degree']} evaluated with {p['method']}"
                                      for p in info]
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
        rule_name=rule.name, graph=G, roots=tuple(r), depth=C, ring_dim=N, model_size=model_size,
        num_clients=num_clients, pipeline=name, predicted_cost=cost, counts=counts,
        uses_global_model=tracer.uses_global_model, notes=notes, candidates=rows,
        traced_depth=max(G.depth(x) for x in roots), scheme=scheme, plan=plan, plaintext_bits=tb,
        value_bound=bound)
