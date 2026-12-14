"""Writing your own aggregation rule, and what the compiler does with it (no training).

A rule is a Python function decorated with @aggregation. It can combine the
encrypted models, encrypted or plaintext client metrics, non-linear functions
(approximated by polynomials on a declared domain), comparisons and order
statistics, and divisions performed after decryption. This script compiles a
few rules for 8 clients and a model of 100,000 parameters, and prints the
compiler's report: the optimised depth, the ring dimension, the operations, the
fixed-point format under BFV/BGV, the refreshes with the key holders under
threshold CKKS, and the error messages of rules that cannot be compiled.

    python examples/write_a_rule.py

To run a rule in a session, pass it to CrypTFed(custom_aggregation=rule, ...).
"""

import numpy as np
from _shared import SEED  # noqa: F401  (sets up the import path)

from cryptfed.compiler import (
    aggregation,
    approx,
    clip,
    CompilationError,
    compile_aggregation,
    divide_at_decryption,
    median,
    norm_sq,
)

NUM_CLIENTS, MODEL_SIZE = 8, 100_000


@aggregation
def fedavg(r):
    """FedAvg: weights proportional to the sample counts (plaintext)."""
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


@aggregation(value_bound=1.0)
def clipped_updates(r, tau=1e-3):
    """Every coordinate of every update clipped to [-tau, tau] (comparisons, CKKS)."""
    g = r.global_model
    return g + sum(clip(c.model - g, -tau, tau, domain=(-2, 2)) for c in r.clients) * (1 / r.num_clients)


@aggregation(value_bound=1.0)
def coordinate_median(r):
    """The coordinate-wise median: a sorting network, refreshed by the key holders."""
    return median([c.model for c in r.clients], domain=(-1, 1))


def show(rule, scheme, refresh=False):
    print(f"\n--- {rule.name} under {scheme.upper()}{' (threshold, with refreshes)' if refresh else ''} " + '-' * 30)
    try:
        program = compile_aggregation(
            rule,
            NUM_CLIENTS,
            MODEL_SIZE,
            scheme=scheme,
            refresh=refresh,
            weights=[100 + 37 * i for i in range(NUM_CLIENTS)],
        )
        print(program.explain())
    except CompilationError as e:
        print(f"CompilationError: {e}")


def main():
    for rule in (fedavg, loss_weighted, trust_fedavg):
        for scheme in ('ckks', 'bfv', 'bgv'):
            show(rule, scheme)
    show(clipped_updates, 'ckks')
    show(coordinate_median, 'ckks')  # too deep for one context: refused
    show(coordinate_median, 'ckks', refresh=True)  # threshold CKKS: refreshed by the key holders
    show(coordinate_median, 'bfv')  # comparisons are CKKS only

    print('\n--- what cannot be compiled ' + '-' * 40)

    @aggregation
    def python_branch(r):
        return sum(c.model if c.model > 0 else 0 for c in r.clients)

    @aggregation
    def encrypted_division(r):
        return sum(c.model for c in r.clients) / norm_sq(r.clients[0].model)

    for rule in (python_branch, encrypted_division):
        try:
            compile_aggregation(rule, 2, 10)
        except CompilationError as e:
            print(f'{rule.name}: {e}\n')


if __name__ == '__main__':
    main()
