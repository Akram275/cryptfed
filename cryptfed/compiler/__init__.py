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
"""
from .dsl import (Aggregation, AggregationRound, ClientView, CompilationError, Encrypted, aggregation,
                  approx, divide_at_decryption, dot, mean, norm_sq, poly, sum_slots)
from .program import CompiledAggregation, compile_aggregation

__all__ = [
    'aggregation', 'Aggregation', 'AggregationRound', 'ClientView', 'Encrypted', 'CompilationError',
    'sum_slots', 'dot', 'norm_sq', 'mean', 'poly', 'approx', 'divide_at_decryption',
    'compile_aggregation', 'CompiledAggregation',
]
