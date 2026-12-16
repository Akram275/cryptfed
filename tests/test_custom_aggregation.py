"""Custom aggregations compiled and run inside CrypTFed sessions."""

import random

import numpy as np
import pytest

from conftest import make_clients, make_model
from cryptfed import CrypTFed
from cryptfed.compiler import aggregation, approx, clip, divide_at_decryption, norm_sq


@aggregation
def fedavg(r):
    return sum(c.weight / r.total_weight * c.model for c in r.clients)


@aggregation
def normalised_trust(r):
    g = r.global_model
    num, den = 0, 0
    for c in r.clients:
        delta = c.model - g
        w = c.weight * approx(lambda t: np.exp(-t), norm_sq(delta), domain=(0, 4))
        num, den = num + w * delta, den + w
    return divide_at_decryption(den * g + num, den)


@aggregation(metrics={'quality': 'encrypted'})
def quality_weighted(r):
    return sum(c.metric('quality') * c.model for c in r.clients)


@aggregation(value_bound=1.0)
def clipped_updates(r):
    # coordinate-wise clipping of each update (a comparison, lowered to polynomials)
    g = r.global_model
    return g + sum(clip(c.model - g, -1e-3, 1e-3, domain=(-0.1, 0.1)) for c in r.clients) * (1 / len(r.clients))


def _flat(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


def _run(test_data, rounds=1, seed=0, **kwargs):
    random.seed(seed)
    clients = kwargs.pop('clients', None) or make_clients(3, deterministic_seed=1)
    orchestrator = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        num_rounds=rounds,
        enable_benchmarking=False,
        **kwargs,
    )
    return orchestrator, orchestrator.run()


def test_compiled_fedavg_equals_builtin_in_plaintext(test_data):
    _, builtin = _run(test_data, use_fhe=False, aggregator_name='plaintext_fedavg')
    _, custom = _run(test_data, use_fhe=False, custom_aggregation=fedavg)
    np.testing.assert_allclose(_flat(custom), _flat(builtin), atol=1e-6)


def test_compiled_fedavg_under_ckks_equals_plaintext(test_data):
    _, plain = _run(test_data, use_fhe=False, custom_aggregation=fedavg)
    orchestrator, enc = _run(test_data, fhe_scheme='ckks', custom_aggregation=fedavg)
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)
    # FedAvg needs one level (the weights); the context was sized for it.
    assert orchestrator.server.fhe_manager.mult_depth == 1
    assert orchestrator.server.aggregator.last_program.depth == 1


def test_threshold_trust_rule_with_division_after_decryption(test_data):
    _, plain = _run(test_data, use_fhe=False, custom_aggregation=normalised_trust)
    orchestrator, enc = _run(
        test_data,
        crypto_setting='threshold',
        threshold_parties=3,
        fhe_scheme='threshold_ckks',
        custom_aggregation=normalised_trust,
    )
    program = orchestrator.server.aggregator.last_program
    assert program.has_divisor and program.depth < program.traced_depth
    assert orchestrator.server.fhe_manager.cc.GetRingDimension() == program.ring_dim
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)


@pytest.mark.parametrize("setting", [pytest.param('single_key', marks=pytest.mark.slow), 'threshold'])
def test_clipping_rule_under_ckks_equals_plaintext(test_data, setting):
    _, plain = _run(test_data, use_fhe=False, custom_aggregation=clipped_updates)
    kw = (
        dict(crypto_setting='threshold', threshold_parties=3, fhe_scheme='threshold_ckks')
        if setting == 'threshold'
        else dict(fhe_scheme='ckks')
    )
    orchestrator, enc = _run(test_data, custom_aggregation=clipped_updates, **kw)
    program = orchestrator.server.aggregator.last_program
    assert program.pipeline.startswith('cmp[') and program.depth < program.traced_depth
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)
    # the clipping binds: the result is not plain FedAvg
    _, avg = _run(test_data, use_fhe=False, custom_aggregation=fedavg)
    assert np.max(np.abs(_flat(enc) - _flat(avg))) > 5e-4


def test_encrypted_client_metric(test_data):
    def metrics_fn(model, validation_data, previous_weights=None):
        return {'quality': 0.25}

    def clients():
        cs = make_clients(3, deterministic_seed=1, use_payload_mode=True, custom_metrics_fn=metrics_fn)
        for c in cs:
            c.add_payload_item_config('quality', 'statistic', encrypt=True)
        return cs

    _, plain = _run(test_data, use_fhe=False, custom_aggregation=quality_weighted, clients=clients())
    _, enc = _run(test_data, fhe_scheme='ckks', custom_aggregation=quality_weighted, clients=clients())
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)


def test_metric_sent_in_plaintext_but_declared_encrypted_is_rejected(test_data):
    clients = make_clients(3, use_payload_mode=True, custom_metrics_fn=lambda *a, **k: {'quality': 1.0})
    with pytest.raises(ValueError, match="declared encrypted"):
        _run(test_data, fhe_scheme='ckks', custom_aggregation=quality_weighted, clients=clients)


@pytest.mark.parametrize("scheme", ["bfv", "bgv", "threshold_bfv", "threshold_bgv"])
def test_compiled_fedavg_under_integer_schemes(test_data, scheme):
    _, plain = _run(test_data, use_fhe=False, custom_aggregation=fedavg)
    kwargs = dict(crypto_setting='threshold', threshold_parties=3) if scheme.startswith('threshold') else {}
    orchestrator, enc = _run(test_data, fhe_scheme=scheme, custom_aggregation=fedavg, **kwargs)
    program = orchestrator.server.aggregator.last_program
    manager = orchestrator.server.fhe_manager
    assert program.scheme == scheme.replace('threshold_', '') and program.precision_bits == 16
    assert program.plan.max_const_error == 0.0  # sample-count weights are exact fractions
    assert manager.plaintext_bits == program.plaintext_bits
    # Exact arithmetic: only the 2^-16 input quantisation differs from plaintext.
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=2e-5)


@aggregation(metrics={'quality': 'encrypted'}, value_bound=4.0)
def quality_normalised(r):
    num = sum(c.metric('quality') * c.model for c in r.clients)
    return divide_at_decryption(num, sum(c.metric('quality') for c in r.clients))


@aggregation(value_bound=2.0)
def damped_distance(r):
    g = r.global_model
    terms = [(1 - 0.01 * norm_sq(c.model - g)) * (c.model - g) for c in r.clients]
    return g + 0.5 * sum(terms) / r.num_clients


@pytest.mark.parametrize(
    "scheme,rule,metric",
    [
        ("bfv", quality_normalised, True),
        ("threshold_bgv", quality_normalised, True),
        ("bfv", damped_distance, False),
    ],
)
def test_integer_schemes_run_products_divisions_and_slot_sums(test_data, scheme, rule, metric):
    def clients():
        if not metric:
            return make_clients(3, deterministic_seed=1)
        cs = make_clients(
            3,
            deterministic_seed=1,
            use_payload_mode=True,
            custom_metrics_fn=lambda m, v, previous_weights=None: {'quality': 0.5 + random.random()},
        )
        for c in cs:
            c.add_payload_item_config('quality', 'statistic', encrypt=True)
        return cs

    kwargs = dict(crypto_setting='threshold', threshold_parties=3) if scheme.startswith('threshold') else {}
    _, plain = _run(test_data, use_fhe=False, custom_aggregation=rule, clients=clients())
    orchestrator, enc = _run(test_data, fhe_scheme=scheme, custom_aggregation=rule, clients=clients(), **kwargs)
    program = orchestrator.server.aggregator.last_program
    tolerance = 50 * 2.0**-program.precision_bits
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=tolerance)


@aggregation(metrics={'accuracy': 'plain'})
def accuracy_weighted(r):
    total = sum(c['accuracy'] for c in r.clients)
    return sum(c['accuracy'] / total * c.model for c in r.clients)


@pytest.mark.parametrize("scheme", ["bfv", "bgv"])
def test_plaintext_metrics_unknown_at_setup_still_fit(test_data, scheme):
    # The context is sized before any metric exists; real values make inexact
    # weights, which need more plaintext bits than the setup's placeholders.
    def clients():
        cs = make_clients(
            3,
            deterministic_seed=1,
            use_payload_mode=True,
            custom_metrics_fn=lambda m, v, previous_weights=None: {'accuracy': 0.3 + 0.7 * random.random()},
        )
        return cs

    _, plain = _run(test_data, rounds=2, use_fhe=False, custom_aggregation=accuracy_weighted, clients=clients())
    orchestrator, enc = _run(
        test_data, rounds=2, fhe_scheme=scheme, custom_aggregation=accuracy_weighted, clients=clients()
    )
    program = orchestrator.server.aggregator.last_program
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=50 * 2.0**-program.precision_bits)


def test_custom_aggregation_configuration_errors(test_data):
    from cryptfed.compiler import CompilationError

    trust = normalised_trust
    with pytest.raises(CompilationError, match="does not fit BFV"):
        CrypTFed(
            model_fn=make_model,
            clients=make_clients(2),
            test_data=test_data,
            fhe_scheme='bfv',
            custom_aggregation=trust,
            enable_benchmarking=False,
        ).run()
    with pytest.raises(ValueError, match="not both"):
        CrypTFed(
            model_fn=make_model,
            clients=make_clients(2),
            test_data=test_data,
            aggregator_name='ckks_fedavg',
            custom_aggregation=fedavg,
        )
    with pytest.raises(TypeError, match="@aggregation"):
        CrypTFed(
            model_fn=make_model,
            clients=make_clients(2),
            test_data=test_data,
            custom_aggregation=lambda r: r.clients[0].model,
        )


@pytest.mark.parametrize("scheme", ["ckks", "bfv"])
def test_rounds_with_the_same_clients_reuse_the_program(test_data, scheme, monkeypatch):
    from cryptfed.aggregators.compiled_aggregator import CompiledAggregator

    orchestrator, cached = _run(
        test_data, rounds=3, fhe_scheme=scheme, custom_aggregation=normalised_trust if scheme == 'ckks' else fedavg
    )
    assert orchestrator.server.aggregator.last_stats['compile_cached']
    monkeypatch.setattr(CompiledAggregator, 'PROGRAM_CACHE_SIZE', 0)
    orchestrator, fresh = _run(
        test_data, rounds=3, fhe_scheme=scheme, custom_aggregation=normalised_trust if scheme == 'ckks' else fedavg
    )
    assert not orchestrator.server.aggregator.last_stats['compile_cached']
    np.testing.assert_allclose(_flat(cached), _flat(fresh), atol=1e-4)


def test_rounds_with_other_weights_compile_again(test_data):
    clients = make_clients(3, deterministic_seed=1)
    orchestrator = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        num_rounds=1,
        fhe_scheme='ckks',
        custom_aggregation=fedavg,
        enable_benchmarking=False,
    )
    orchestrator.run()
    aggregator = orchestrator.server.aggregator
    _, first = aggregator._program_for(3, 4, dict(weights=[1, 2, 3], client_ids=None, metric_values=[{}] * 3))
    _, again = aggregator._program_for(3, 4, dict(weights=[1, 2, 3], client_ids=None, metric_values=[{}] * 3))
    _, other = aggregator._program_for(3, 4, dict(weights=[1, 2, 4], client_ids=None, metric_values=[{}] * 3))
    assert (first, again, other) == (False, True, False)
