"""Use case: heterogeneous (non-IID) clients on CIFAR-10, encrypted end to end.

Twenty clients hold label-skewed shares of CIFAR-10, drawn from a Dirichlet
distribution (alpha = 0.1: one or two classes per client, alpha = 100: close
to IID), and half of them take part in each round. The server aggregates under
CKKS with four strategies against heterogeneity:

  fedavg         FedAvg (built-in encrypted aggregator)
  fedavgm        FedAvg with server momentum 0.9 (Hsu et al., 2019)
  fedprox        FedProx: a proximal term mu = 0.01 in local training (Li et al., 2020)
  loss_weighted  a compiled rule that weights each client by its sample count
                 times the loss of the global model on its data, sent encrypted,
                 in the spirit of q-FFL (Li et al., 2020): clients the model
                 serves badly count more
  plain_fedavg   plaintext FedAvg, as a reference

Besides the test accuracy, the script reports the accuracy of the final model
on every client's own held-out data, whose spread measures how fairly the model
serves heterogeneous clients.

    python examples/noniid_cifar10.py --list
    python examples/noniid_cifar10.py 0.1:loss_weighted
"""

import numpy as np
from _shared import (
    cifar_cnn,
    evaluate_per_client,
    fhe_settings,
    load_image_dataset,
    parse_args,
    RESULTS,
    run_session,
    seed_everything,
    SEED,
)

from cryptfed.compiler import aggregation, divide_at_decryption
from cryptfed.data import dirichlet_split, label_distribution, make_clients

CLIENTS, SAMPLING, LOCAL_EPOCHS, HOLDOUT = 20, 0.5, 2, 0.15


@aggregation(metrics={'loss': 'encrypted'}, value_bound=4.0)
def loss_weighted(r):
    num, den = 0, 0
    for c in r.clients:
        w = c.weight * c['loss']
        num, den = num + w * c.model, den + w
    return divide_at_decryption(num, den)


def global_model_loss(model, validation_data=None, previous_weights=None):
    """Loss of the global model the client received, on the client's held-out data."""
    x_val, y_val = validation_data
    current = model.get_weights()
    if previous_weights is not None:
        model.set_weights(previous_weights)
    loss = float(model.evaluate(x_val, y_val, verbose=0)[0])
    model.set_weights(current)
    return {'loss': min(loss, 3.9)}


ALPHAS = ['0.1', '0.5', '100']
RULES = {
    'plain_fedavg': dict(aggregator_name='plaintext_fedavg', use_fhe=False),
    'fedavg': dict(aggregator_name='ckks_fedavg', **fhe_settings('ckks')),
    'fedavgm': dict(aggregator_name='fedavgm', aggregator_args={'mu': 0.9}, **fhe_settings('ckks')),
    'fedprox': dict(aggregator_name='ckks_fedavg', **fhe_settings('ckks')),
    'loss_weighted': dict(custom_aggregation=loss_weighted, **fhe_settings('ckks')),
}
CONFIGS = [f'{a}:{r}' for a in ALPHAS for r in RULES]


def main():
    args = parse_args(__doc__.splitlines()[0], CONFIGS, default_rounds=30)
    out = args.out or RESULTS / 'noniid_cifar10'
    (x, y), test = load_image_dataset('cifar10')
    if args.quick:
        keep = np.random.default_rng(SEED).permutation(len(x))[:10000]
        x, y = x[keep], y[keep]
    for config in args.configs:
        alpha, rule = config.split(':')
        seed_everything()
        parts = dirichlet_split(y, CLIENTS, float(alpha), seed=SEED, min_size=40 if args.quick else 64)
        heldout, train = {}, []
        for k, p in enumerate(parts):
            p = np.random.default_rng(SEED + k).permutation(p)
            cut = max(32, int(HOLDOUT * len(p)))
            heldout[f'client_{k}'] = (x[p[:cut]], y[p[:cut]])
            train.append(p[cut:])

        def per_client_args(name, idx):
            kw = dict(deterministic_seed=SEED + int(name.rsplit('_', 1)[1]))
            if rule == 'fedprox':
                kw['proximal_mu'] = 0.01
            if rule == 'loss_weighted':
                kw.update(use_payload_mode=True, validation_data=heldout[name], custom_metrics_fn=global_model_loss)
            return kw

        clients = make_clients(x, y, train, cifar_cnn, local_epochs=LOCAL_EPOCHS, per_client=per_client_args)
        if rule == 'loss_weighted':
            for c in clients:
                c.add_payload_item_config('loss', 'statistic', encrypt=True)
        skew = label_distribution(y, parts)
        kwargs = {k: v for k, v in RULES[rule].items()}
        summary, model = run_session(
            out,
            config.replace(':', '__'),
            cifar_cnn,
            clients,
            test,
            args.rounds,
            client_sampling_proportion=SAMPLING,
            **kwargs,
        )
        accs = np.array(list(evaluate_per_client(model, heldout).values()))
        summary.update(
            alpha=float(alpha),
            rule=rule,
            client_sizes=[int(len(p)) for p in train],
            classes_per_client=float(np.mean((skew > 0.05).sum(1))),
            client_accuracy=accs.tolist(),
            client_accuracy_mean=float(accs.mean()),
            client_accuracy_worst10=float(np.sort(accs)[: max(1, len(accs) // 10)].mean()),
            client_accuracy_std=float(accs.std()),
        )
        import json

        (out / f"{config.replace(':', '__')}.json").write_text(json.dumps(summary, indent=1))
        print(
            config,
            'client accuracy mean/worst10/std',
            summary['client_accuracy_mean'],
            summary['client_accuracy_worst10'],
            summary['client_accuracy_std'],
            flush=True,
        )


if __name__ == '__main__':
    main()
