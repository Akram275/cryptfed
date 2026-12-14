"""Use case: weighting clients by the quality of their data, without seeing it.

Ten hospitals, banks or phones train LeNet-5 on MNIST, and three of them have
very noisy labels (simulated by shuffling their labels). Each client reports
the loss of its model on its own held-out data, encrypted, and a compiled rule
lowers the weight of the clients with a high loss. The server sees neither the
losses nor the models.

  loss_exp   weights n_i * exp(-loss_i), compiled for CKKS
  loss_quad  weights n_i * (3 - loss_i)^2, a low-degree variant that also fits
             the exact integer schemes BFV and BGV

Client-reported metrics are only as honest as the clients: this protects
against honest clients with poor data, not against malicious ones (see
robust_aggregation.py for those).

    python examples/client_quality.py --list
    python examples/client_quality.py loss_exp:threshold_ckks
"""

import numpy as np
from _shared import fhe_settings, load_image_dataset, parse_args, RESULTS, run_session, seed_everything, lenet5, SEED

from cryptfed.compiler import aggregation, approx, divide_at_decryption
from cryptfed.data import iid_split, make_clients

NOISY = (0, 1, 2)


@aggregation(metrics={'val_loss': 'encrypted'})
def loss_exp(r):
    num, den = 0, 0
    for c in r.clients:
        w = c.weight * approx(lambda l: np.exp(-l), c['val_loss'], domain=(0, 5))
        num, den = num + w * c.model, den + w
    return divide_at_decryption(num, den)


@aggregation(metrics={'val_loss': 'encrypted'}, value_bound=3.0)
def loss_quad(r):
    num, den = 0, 0
    for c in r.clients:
        s = 3.0 - c['val_loss']
        w = c.weight / r.total_weight * s * s
        num, den = num + w * c.model, den + w
    return divide_at_decryption(num, den)


CONFIGS = {
    'fedavg:ckks': dict(aggregator_name='ckks_fedavg', **fhe_settings('ckks')),
    'loss_exp:ckks': dict(custom_aggregation=loss_exp, **fhe_settings('ckks')),
    'loss_exp:threshold_ckks': dict(custom_aggregation=loss_exp, **fhe_settings('threshold_ckks')),
    'loss_quad:bfv': dict(custom_aggregation=loss_quad, **fhe_settings('bfv')),
    'loss_quad:threshold_bgv': dict(custom_aggregation=loss_quad, **fhe_settings('threshold_bgv')),
}


def main():
    args = parse_args(__doc__.splitlines()[0], list(CONFIGS), default_rounds=10)
    out = args.out or RESULTS / 'client_quality'
    (x, y), test = load_image_dataset('mnist')
    per_client = 500 if args.quick else 6000
    parts = [p[:per_client] for p in iid_split(len(x), 10, seed=SEED)]
    for config in args.configs:
        seed_everything()

        heldout = {f'client_{k}': p[-len(p) // 10 :] for k, p in enumerate(parts)}
        train = [p[: -len(p) // 10] for p in parts]

        def per_client_args(name, idx):
            i = int(name.rsplit('_', 1)[1])
            x_val, y_val = x[heldout[name]], y[heldout[name]]

            def metric(model, *_, **__):  # clipped below 2.95: inside the rules' declared range
                return {'val_loss': min(float(model.evaluate(x_val, y_val, verbose=0)[0]), 2.95)}

            return dict(
                deterministic_seed=SEED + i,
                byzantine=i in NOISY,
                attack_type='label_shuffling' if i in NOISY else None,
                use_payload_mode=True,
                custom_metrics_fn=metric,
            )

        clients = make_clients(x, y, train, lenet5, local_epochs=1, per_client=per_client_args)
        for c in clients:
            c.add_payload_item_config('val_loss', 'statistic', encrypt=True)
        run_session(out, config.replace(':', '__'), lenet5, clients, test, args.rounds, **CONFIGS[config])


if __name__ == '__main__':
    main()
