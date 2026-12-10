"""
Inspecting compiled aggregations (no training)

Shows what the aggregation compiler does with a few rules: the optimised
depth, the ring size, the operations it will run, the fixed-point format under
BFV/BGV, and the error messages for rules that cannot be evaluated
homomorphically.

    python inspect_compiled_aggregation.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np

from cryptfed.compiler import (CompilationError, aggregation, approx, compile_aggregation,
                               divide_at_decryption, norm_sq)

NUM_CLIENTS, MODEL_SIZE = 8, 100_000


@aggregation
def fedavg(r):
    return sum(c.weight / r.total_weight * c.model for c in r.clients)


@aggregation(metrics={'val_loss': 'encrypted'}, value_bound=4.0)
def loss_weighted(r):
    """Clients with a lower (encrypted) validation loss count more."""
    num, den = 0, 0
    for c in r.clients:
        w = c.weight * (4.0 - c['val_loss'])
        num, den = num + w * c.model, den + w
    return divide_at_decryption(num, den)


@aggregation
def trust_fedavg(r, eta=0.5):
    """Updates far from the global model are damped by exp(-4 * distance)."""
    g = r.global_model
    terms = []
    for c in r.clients:
        delta = c.model - g
        trust = approx(lambda t: np.exp(-4 * t), 0.5 * norm_sq(delta), domain=(0, 1))
        terms.append(c.weight / r.total_weight * trust * delta)
    return g + eta * sum(terms)


def show(rule, scheme):
    print(f"\n--- {rule.name} under {scheme.upper()} " + "-" * 40)
    try:
        program = compile_aggregation(rule, NUM_CLIENTS, MODEL_SIZE, scheme=scheme,
                                      weights=[100 + 37 * i for i in range(NUM_CLIENTS)])
        print(program.explain())
    except CompilationError as e:
        print(f"CompilationError: {e}")


def main():
    for rule in (fedavg, loss_weighted, trust_fedavg):
        for scheme in ('ckks', 'bfv', 'bgv'):
            show(rule, scheme)

    print("\n--- what cannot be compiled " + "-" * 40)

    @aggregation
    def clipped(r):
        return sum(c.model if c.model > 0 else 0 for c in r.clients)

    @aggregation
    def self_normalised(r):
        return sum(c.model for c in r.clients) / norm_sq(r.clients[0].model)

    for rule in (clipped, self_normalised):
        try:
            compile_aggregation(rule, 2, 10)
        except CompilationError as e:
            print(f"{rule.name}: {e}\n")


if __name__ == "__main__":
    main()
