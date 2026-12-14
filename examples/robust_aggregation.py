"""Use case: Byzantine-robust aggregation on encrypted updates.

Ten clients train a CNN on Fashion-MNIST and three of them are malicious. The
server must resist them without ever seeing a client's model. The coordinate-
wise median, the trimmed mean and Krum are written as compiled rules (a few
lines each, below) and run under threshold CKKS: the compiler turns their
comparisons into polynomials and refreshes the ciphertexts with the three key
holders when they run out of levels. The built-in SecureKrum, which decrypts
the pairwise distances between models but not the models, and the plaintext
versions of the same aggregators are run as references.

    python examples/robust_aggregation.py --list
    python examples/robust_aggregation.py sign_flipping:median        # one run
    python examples/robust_aggregation.py --quick none:median          # smoke test

Declared bounds. A polynomial comparison is only correct inside the domain the
rule declares, and a client chooses its own inputs. The attacks used here
(sign flipping, label shuffling) stay inside the bounds below by construction.
An attacker that sends values beyond them breaks the comparisons, and CrypTFed
does not enforce the bounds yet (see the README).
"""

from _shared import fhe_settings, load_image_dataset, parse_args, RESULTS, run_session, seed_everything, small_cnn, SEED

from cryptfed.compiler import aggregation, argmin, median, norm_sq, select, sort, trimmed_mean
from cryptfed.data import iid_split, make_clients

CLIENTS, PER_CLIENT, F = 10, 3000, 3
B = 1.0  # every weight of the model lies in [-B, B] (0.75 after 15 rounds in our runs)
D = 1500.0  # squared distance between two models (honest pairs: ~0.6, sign-flipped: ~600)
TOL = 100.0  # Krum's tolerance: scores this close to the best one share the selection


@aggregation(value_bound=B)
def enc_median(r):
    return median([c.model for c in r.clients], domain=(-B, B), precision=1e-4)


@aggregation(value_bound=B)
def enc_trimmed_mean(r):
    return trimmed_mean([c.model for c in r.clients], F, domain=(-B, B), precision=1e-4)


@aggregation(value_bound=B)
def enc_krum(r, f=F):
    ms, n = [c.model for c in r.clients], r.num_clients
    d = {}
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = norm_sq(ms[i] - ms[j])
    k = n - f - 2
    scores = [sum(sort([d[i, j] for j in range(n) if j != i], domain=(0, D))[:k]) for i in range(n)]
    return select(argmin(scores, TOL, domain=(0, k * D)), ms)


ATTACKS = ['none', 'sign_flipping', 'label_shuffling']
RULES = {
    # name: CrypTFed arguments
    'fedavg': dict(aggregator_name='auto', **fhe_settings('threshold_ckks')),
    'median': dict(custom_aggregation=enc_median, **fhe_settings('threshold_ckks')),
    'trimmed_mean': dict(custom_aggregation=enc_trimmed_mean, **fhe_settings('threshold_ckks')),
    'krum': dict(custom_aggregation=enc_krum, **fhe_settings('threshold_ckks')),
    # built-in: decrypts the pairwise distances (not the models) to pick the Krum winner
    'secure_krum': dict(aggregator_name='secure_krum', aggregator_args={'f': F}, **fhe_settings('ckks')),
    'plain_fedavg': dict(aggregator_name='plaintext_fedavg', use_fhe=False),
    'plain_median': dict(aggregator_name='median', use_fhe=False),
    'plain_trimmed_mean': dict(aggregator_name='trimmed_mean', aggregator_args={'beta': F}, use_fhe=False),
    'plain_krum': dict(aggregator_name='krum', aggregator_args={'f': F}, use_fhe=False),
}
CONFIGS = [f'{a}:{r}' for a in ATTACKS for r in RULES]


def main():
    args = parse_args(__doc__.splitlines()[0], CONFIGS, default_rounds=15)
    out = args.out or RESULTS / 'robust_aggregation'
    (x, y), test = load_image_dataset('fashion')
    per_client = 300 if args.quick else PER_CLIENT
    parts = [p[:per_client] for p in iid_split(len(x), CLIENTS, seed=SEED)]
    for config in args.configs:
        attack, rule = config.split(':')
        seed_everything()
        bad = set(range(F)) if attack != 'none' else set()

        def per_client_args(name, idx, bad=bad, attack=attack):
            i = int(name.rsplit('_', 1)[1])
            return dict(deterministic_seed=SEED + i, byzantine=i in bad, attack_type=attack if i in bad else None)

        clients = make_clients(x, y, parts, small_cnn, local_epochs=1, per_client=per_client_args)
        run_session(
            out,
            config.replace(':', '__'),
            small_cnn,
            clients,
            test,
            args.rounds,
            extra={'attack': attack, 'rule': rule, 'attackers': sorted(bad)},
            **RULES[rule],
        )


if __name__ == '__main__':
    main()
