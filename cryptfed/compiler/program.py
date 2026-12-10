"""Compile an Aggregation into an optimised, executable graph."""
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import passes
from .cost import predict
from .dsl import Aggregation, CompilationError
from .ir import Graph
from .runtime import execute

# Power-basis evaluators lose all precision above this degree (measured: degree 31
# gives errors of 1e-3 to 0.4); higher degrees use Horner or Chebyshev.
MAX_POWER_BASIS_DEGREE = 15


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

    @property
    def has_divisor(self) -> bool:
        return len(self.roots) == 2

    @property
    def chunks(self) -> int:
        return max(1, math.ceil(self.model_size / (self.ring_dim // 2)))

    def leaf_names(self) -> List[str]:
        return sorted({self.graph.attr(n)[0] for n in self.graph.topo(self.roots) if self.graph.op(n) == 'var'})

    def run_encrypted(self, cc: Any, slot_count: int, bindings: Dict[str, Any]):
        """Evaluate with OpenFHE. Returns (model_chunks, divisor_ciphertext_or_None, stats)."""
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
            f"Aggregation '{self.rule_name}' for {self.num_clients} clients, {self.model_size} parameters",
            f"  chosen pipeline : {self.pipeline}",
            f"  depth           : {self.depth} (as written: {self.traced_depth})",
            f"  ring dimension  : {self.ring_dim} ({self.chunks} ciphertexts per model)",
            f"  operations      : {c['ctct']} ct*ct, {c['ptct']} pt*ct, {c['sums']} slot sums"
            + (f", {c['cheb']} Chebyshev series" if c.get('cheb') else ''),
            f"  predicted cost  : {self.predicted_cost / 1000:.2f} (relative, ~seconds on 8 cores)",
        ]
        if self.has_divisor:
            lines.append("  output          : model / encrypted scalar, divided after decryption")
        lines += [f"  note            : {n}" for n in self.notes]
        lines.append("  candidates (depth, ring, cost):")
        for cand in sorted(self.candidates, key=lambda x: (not x['feasible'], x['cost'])):
            flag = '' if cand['feasible'] else '  [exceeds the context depth]'
            if cand.get('unsafe'):
                flag = '  [skipped: power basis above degree %d]' % MAX_POWER_BASIS_DEGREE
            lines.append(f"    {cand['pipeline']:<32} {cand['depth']:>3} {cand['ring']:>7} "
                         f"{cand['cost'] / 1000:>8.2f}{flag}")
        return '\n'.join(lines)


def _candidates(G, roots):
    domains = passes.base_domains(G, roots)
    out = [('as written', roots, [])]
    folded = passes.fold(G, roots)
    out.append(('fold+balance', passes.balance(G, folded), []))
    for m in ('estrin', 'ps', 'cheb', 'horner'):
        r1, info1 = passes.polysynth(G, roots, m, domains)
        if info1:
            out.append((f'poly[{m}]+fold+balance', passes.balance(G, passes.fold(G, r1)), info1))
        r2, info2 = passes.polysynth(G, folded, m, domains)
        if info2:
            out.append((f'fold+poly[{m}]+balance', passes.balance(G, r2), info2))
    return out


def compile_aggregation(rule: Aggregation, num_clients: int, model_size: int, *,
                        weights=None, client_ids=None, metric_values=None,
                        ring_for_depth: Optional[Callable[[int], int]] = None,
                        context_depth: Optional[int] = None, ring_dim: Optional[int] = None,
                        max_depth: int = 30) -> CompiledAggregation:
    """Trace `rule` for `num_clients` clients and pick the cheapest optimised graph.

    Before a session (no context yet) every candidate is costed at the ring OpenFHE
    would choose for its depth. Inside a session pass the context's depth and ring
    dimension: candidates deeper than the context are rejected.
    """
    if not isinstance(rule, Aggregation):
        raise TypeError("rule must be an Aggregation (decorate the function with @aggregation).")
    tracer, roots = rule.trace(num_clients, model_size, weights, client_ids, metric_values)
    G = tracer.G
    if not all(G.enc(r) for r in roots):
        raise CompilationError("The returned model does not depend on any encrypted input.")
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
