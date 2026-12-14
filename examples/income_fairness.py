"""Use case: cross-silo income prediction across US states, with fairness.

Each of 20 US states is a client holding its own census records (ACSIncome,
2018), so the data is naturally heterogeneous: the states differ in size,
income distribution and demographics. They train a model that predicts
whether a person earns more than $50,000 a year.

Besides its encrypted model, each state sends the statistical parity
difference (SPD) between men and women of its local model, encrypted as well,
and a compiled rule weights the states by exp(-lam * SPD): the less biased a
state's model, the more it counts. The server learns neither the models nor
the SPDs, and the key holders only decrypt the weighted sum and the sum of
the weights. The rule runs under threshold CKKS. It does not fit BFV or BGV,
whose plaintext modulus cannot hold the fixed-point scale of a degree-7
polynomial times a model (the compiler explains why when asked to).

    python examples/income_fairness.py --list
    python examples/income_fairness.py fair5:threshold_ckks
"""

import json

import numpy as np
from _shared import (
    ACS_STATES,
    evaluate_per_client,
    fhe_settings,
    load_acs_income,
    parse_args,
    RESULTS,
    run_session,
    seed_everything,
    SEED,
    tabular_mlp,
)

from cryptfed.compiler import aggregation, approx, divide_at_decryption
from cryptfed.data import make_clients

TRAIN, VAL, TEST = 3000, 500, 1000  # records per state


def spd(model, x, sex):
    """|P(prediction = 1 | man) - P(prediction = 1 | woman)|."""
    pred = model.predict(x, verbose=0).ravel() > 0.5
    return float(abs(pred[sex == 1].mean() - pred[sex == 2].mean()))


def fair_rule(lam):
    @aggregation(metrics={'spd': 'encrypted'})
    def fair(r):
        num, den = 0, 0
        for c in r.clients:
            w = c.weight * approx(lambda s: np.exp(-lam * s), c['spd'], domain=(0, 1))
            num, den = num + w * c.model, den + w
        return divide_at_decryption(num, den)

    fair.name = f'fair{lam}'
    return fair


RULES = {
    'fedavg:plaintext': dict(aggregator_name='plaintext_fedavg', use_fhe=False),
    'fedavg:threshold_ckks': dict(aggregator_name='auto', **fhe_settings('threshold_ckks')),
    'fair5:plaintext': dict(custom_aggregation=fair_rule(5), use_fhe=False),
    'fair5:threshold_ckks': dict(custom_aggregation=fair_rule(5), **fhe_settings('threshold_ckks')),
    'fair20:threshold_ckks': dict(custom_aggregation=fair_rule(20), **fhe_settings('threshold_ckks')),
}


def main():
    args = parse_args(__doc__.splitlines()[0], list(RULES), default_rounds=30)
    out = args.out or RESULTS / 'income_fairness'
    states = ACS_STATES[:4] if args.quick else ACS_STATES
    data = load_acs_income(states)
    split = {}
    for k, s in enumerate(states):
        x, y, sex = data[s]
        p = np.random.default_rng(SEED + k).permutation(len(x))
        tr, va, te = p[:TRAIN], p[TRAIN : TRAIN + VAL], p[TRAIN + VAL : TRAIN + VAL + TEST]
        split[s] = dict(train=(x[tr], y[tr]), val=(x[va], y[va], sex[va]), test=(x[te], y[te], sex[te]))
    x_test = np.concatenate([split[s]['test'][0] for s in states])
    y_test = np.concatenate([split[s]['test'][1] for s in states])
    sex_test = np.concatenate([split[s]['test'][2] for s in states])
    x_all = np.concatenate([split[s]['train'][0] for s in states])
    y_all = np.concatenate([split[s]['train'][1] for s in states])
    parts, start = {}, 0
    for s in states:
        parts[s] = np.arange(start, start + TRAIN)
        start += TRAIN

    for config in args.configs:
        seed_everything()
        fair = 'custom_aggregation' in RULES[config]

        def per_client_args(name, idx):
            kw = dict(deterministic_seed=SEED + states.index(name))
            if fair:
                xv, _, sv = split[name]['val']
                kw.update(
                    use_payload_mode=True,
                    validation_data=split[name]['val'],
                    custom_metrics_fn=lambda model, *a, xv=xv, sv=sv, **k: {'spd': spd(model, xv, sv)},
                )
            return kw

        clients = make_clients(x_all, y_all, parts, tabular_mlp, local_epochs=1, per_client=per_client_args)
        if fair:
            for c in clients:
                c.add_payload_item_config('spd', 'statistic', encrypt=True)
        summary, model = run_session(
            out, config.replace(':', '__'), tabular_mlp, clients, (x_test, y_test), args.rounds, **RULES[config]
        )
        state_acc = evaluate_per_client(model, {s: split[s]['test'][:2] for s in states})
        state_spd = {s: spd(model, split[s]['test'][0], split[s]['test'][2]) for s in states}
        summary.update(
            config=config,
            global_spd=spd(model, x_test, sex_test),
            state_accuracy=state_acc,
            state_spd=state_spd,
            worst_state_accuracy=min(state_acc.values()),
            mean_state_spd=float(np.mean(list(state_spd.values()))),
        )
        (out / f"{config.replace(':', '__')}.json").write_text(json.dumps(summary, indent=1))
        print(
            config,
            'accuracy',
            summary['final_accuracy'],
            'SPD',
            summary['global_spd'],
            'worst state',
            summary['worst_state_accuracy'],
            flush=True,
        )


if __name__ == '__main__':
    main()
