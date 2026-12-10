"""Custom aggregations compiled and run inside CrypTFed sessions."""
import random

import numpy as np
import pytest

from conftest import make_clients, make_model
from cryptfed import CrypTFed
from cryptfed.compiler import aggregation, approx, divide_at_decryption, norm_sq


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


def _flat(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


def _run(test_data, rounds=1, seed=0, **kwargs):
    random.seed(seed)
    clients = kwargs.pop('clients', None) or make_clients(3, deterministic_seed=1)
    orchestrator = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data, num_rounds=rounds,
                            enable_benchmarking=False, **kwargs)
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
    orchestrator, enc = _run(test_data, crypto_setting='threshold', threshold_parties=3,
                             fhe_scheme='threshold_ckks', custom_aggregation=normalised_trust)
    program = orchestrator.server.aggregator.last_program
    assert program.has_divisor and program.depth < program.traced_depth
    assert orchestrator.server.fhe_manager.cc.GetRingDimension() == program.ring_dim
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)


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


def test_custom_aggregation_configuration_errors(test_data):
    with pytest.raises(ValueError, match="supports the schemes"):
        CrypTFed(model_fn=make_model, clients=make_clients(2), test_data=test_data, fhe_scheme='bfv',
                 custom_aggregation=fedavg)
    with pytest.raises(ValueError, match="not both"):
        CrypTFed(model_fn=make_model, clients=make_clients(2), test_data=test_data,
                 aggregator_name='ckks_fedavg', custom_aggregation=fedavg)
    with pytest.raises(TypeError, match="@aggregation"):
        CrypTFed(model_fn=make_model, clients=make_clients(2), test_data=test_data,
                 custom_aggregation=lambda r: r.clients[0].model)
