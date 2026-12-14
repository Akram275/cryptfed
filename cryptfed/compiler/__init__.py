"""Custom aggregation rules written in Python, compiled to efficient CKKS graphs.

    import numpy as np
    from cryptfed.compiler import aggregation, approx, norm_sq, compile_aggregation

    @aggregation
    def trust_fedavg(r, eta=0.5):
        g = r.global_model
        terms = []
        for c in r.clients:
            delta = c.model - g
            trust = approx(lambda t: np.exp(-4 * t), 0.5 * norm_sq(delta), domain=(0, 1))
            terms.append(c.weight / r.total_weight * trust * delta)
        return g + eta * sum(terms)

    print(compile_aggregation(trust_fedavg, num_clients=8, model_size=65536).explain())
    CrypTFed(..., fhe_scheme="ckks", custom_aggregation=trust_fedavg)

The compiler fuses plaintext constants, re-synthesises polynomials with
depth-optimal evaluators (Estrin, Paterson-Stockmeyer, Chebyshev), rebalances
product chains, and picks the candidate with the lowest predicted cost for the
ring dimension its depth requires. The CKKS context is then sized for it.

Comparisons (absolute, sign, minimum, maximum, clip) are polynomial
approximations valid on a declared domain: see cryptfed.compiler.compare.
Order statistics over clients (sort, order_stat, median, trimmed_mean, max_of,
min_of) are compare-exchange networks of them, and argmin, smallest and
select choose clients by score (Krum, Multi-Krum): see cryptfed.compiler.order.
"""

from .dsl import (
    Aggregation,
    AggregationRound,
    ClientView,
    CompilationError,
    Encrypted,
    absolute,
    aggregation,
    approx,
    clip,
    divide_at_decryption,
    dot,
    maximum,
    mean,
    minimum,
    norm_sq,
    poly,
    sign,
    sum_slots,
)
from .order import argmin, max_of, median, min_of, order_stat, select, smallest, sort, trimmed_mean
from .program import CompiledAggregation, compile_aggregation
from .rules import fedavg, fedavg_rule

__all__ = [
    'aggregation',
    'Aggregation',
    'AggregationRound',
    'ClientView',
    'Encrypted',
    'CompilationError',
    'sum_slots',
    'dot',
    'norm_sq',
    'mean',
    'poly',
    'approx',
    'divide_at_decryption',
    'absolute',
    'sign',
    'minimum',
    'maximum',
    'clip',
    'sort',
    'order_stat',
    'median',
    'trimmed_mean',
    'max_of',
    'min_of',
    'argmin',
    'smallest',
    'select',
    'fedavg',
    'fedavg_rule',
    'compile_aggregation',
    'CompiledAggregation',
]
