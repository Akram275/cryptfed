"""Use case: how the cost of encrypted FedAvg scales with the model and the federation.

Runs short sessions (2 rounds) of models with 16k to 2M parameters and of 10
to 100 clients under CKKS, threshold CKKS (3 key holders) and BFV with the
built-in FedAvg, and under CKKS with FedAvg written as a compiled rule (which
sizes the encryption context for it), and records
the cost of every protocol phase: client encryption, upload size, server
aggregation and decryption. Clients train on a few synthetic samples, so the
measurements isolate the cost of the cryptography.

    python examples/scaling.py --list
    python examples/scaling.py ckks:2000000:10
"""

import numpy as np
from _shared import fhe_settings, parse_args, RESULTS, run_session, seed_everything, SEED, sized_model

from cryptfed.compiler import aggregation
from cryptfed.data import make_clients

SCHEMES = ['ckks', 'threshold_ckks', 'bfv', 'compiled_ckks']
SIZES = [16_000, 122_000, 500_000, 2_000_000]
CLIENT_COUNTS = [10, 25, 50, 100]
CONFIGS = [f'{s}:{p}:10' for s in SCHEMES for p in SIZES] + [
    f'{s}:122000:{n}' for s in SCHEMES for n in CLIENT_COUNTS if n != 10
]
FEATURES, SAMPLES = 16, 64


@aggregation
def fedavg(r):
    """FedAvg as a compiled rule: the compiler sizes the CKKS context for it."""
    return sum(c.weight / r.total_weight * c.model for c in r.clients)


def main():
    args = parse_args(__doc__.splitlines()[0], CONFIGS, default_rounds=2)
    out = args.out or RESULTS / 'scaling'
    rng = np.random.default_rng(SEED)
    for config in args.configs:
        scheme, size, n = config.split(':')
        size, n = int(size), int(n)
        if args.quick:
            size, n = min(size, 16_000), min(n, 4)
        seed_everything()
        x = rng.normal(size=(n * SAMPLES, FEATURES)).astype('float32')
        y = (x[:, 0] > 0).astype('float32')
        model_fn = lambda size=size: sized_model(size, FEATURES)  # noqa: E731
        parts = [np.arange(k * SAMPLES, (k + 1) * SAMPLES) for k in range(n)]
        clients = make_clients(x, y, parts, model_fn, local_epochs=1, deterministic_seed=SEED)
        if scheme == 'compiled_ckks':
            kwargs = dict(custom_aggregation=fedavg, **fhe_settings('ckks'))
        else:
            kwargs = dict(aggregator_name='auto', **fhe_settings(scheme))
        run_session(
            out,
            config.replace(':', '__'),
            model_fn,
            clients,
            (x[:256], y[:256]),
            args.rounds,
            extra={'scheme': scheme, 'target_size': size, 'clients': n},
            **kwargs,
        )


if __name__ == '__main__':
    main()
