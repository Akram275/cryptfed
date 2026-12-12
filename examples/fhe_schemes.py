"""Comparing the FHE schemes: BFV, BGV and CKKS, single-key and threshold.

The same MNIST session (10 IID clients, a small CNN) runs in plaintext and
under each of the six FHE configurations, and the script prints where the
cryptographic cost goes: key generation, client encryption, upload size,
server aggregation and decryption. Under the threshold configurations, three
key holders generate the key jointly and all three take part in decryption.

    python examples/fhe_schemes.py                 # all seven configurations
    python examples/fhe_schemes.py bfv threshold_bfv
"""
from _shared import (fhe_settings, load_image_dataset, parse_args, RESULTS, run_session, seed_everything,
                     small_cnn, SEED)

from cryptfed.data import iid_split, make_clients

CONFIGS = ['plaintext', 'ckks', 'bfv', 'bgv', 'threshold_ckks', 'threshold_bfv', 'threshold_bgv']


def main():
    args = parse_args(__doc__.splitlines()[0], CONFIGS, default_rounds=10)
    out = args.out or RESULTS / 'fhe_schemes'
    (x, y), test = load_image_dataset('mnist')
    per_client = 500 if args.quick else 6000
    parts = [p[:per_client] for p in iid_split(len(x), 10, seed=SEED)]
    rows = []
    for scheme in args.configs:
        seed_everything()
        clients = make_clients(x, y, parts, small_cnn, local_epochs=1, deterministic_seed=SEED)
        summary, _ = run_session(out, scheme, small_cnn, clients, test, args.rounds, **fhe_settings(scheme))
        rows.append(summary)

    def f(v, fmt):
        return '-' if v is None else format(v, fmt)

    print(f"\n{'configuration':16}{'accuracy':>9}{'N':>7}{'keygen s':>10}{'enc s':>8}{'upload MB':>11}"
          f"{'aggr s':>8}{'dec s':>8}")
    for r in rows:
        mb = None if r['upload_bytes_per_client'] is None else r['upload_bytes_per_client'] / 1e6
        print(f"{r['name']:16}{f(r['final_accuracy'], '.2f'):>9}{f(r.get('ring_dim'), 'd'):>7}"
              f"{f(r['key_generation_s'], '.2f'):>10}{f(r['encryption_s_per_client'], '.3f'):>8}"
              f"{f(mb, '.2f'):>11}{f(r['aggregation_s_per_round'], '.3f'):>8}{f(r['decryption_s'], '.3f'):>8}")


if __name__ == '__main__':
    main()
