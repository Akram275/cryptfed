"""Local training in worker processes (client_workers > 1)."""

import numpy as np
import pytest

from conftest import make_clients, make_model
from cryptfed import CrypTFed


def _flat(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


def _run(test_data, workers, rounds=2, **kwargs):
    import keras

    # The server's initial model comes from Keras's global random state, which
    # an earlier session's clients have reseeded.
    keras.utils.set_random_seed(0)
    clients = kwargs.pop('clients', None) or make_clients(4, deterministic_seed=1)
    orchestrator = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        num_rounds=rounds,
        enable_benchmarking=False,
        seed=0,
        client_workers=workers,
        **kwargs,
    )
    return orchestrator, orchestrator.run()


def test_parallel_training_matches_sequential(test_data):
    # Workers use fewer threads, so floating-point sums may differ slightly.
    _, sequential = _run(test_data, 1, use_fhe=False)
    _, parallel = _run(test_data, 2, use_fhe=False)
    np.testing.assert_allclose(_flat(parallel), _flat(sequential), atol=1e-5)


def test_parallel_training_with_attacks_sampling_and_fedprox(test_data):
    def clients():
        honest = make_clients(4, deterministic_seed=2)
        from conftest import make_data
        from cryptfed.core.federated_client import FederatedClient

        x, y = make_data(64, seed=9)
        bad = FederatedClient(
            client_id="bad",
            model_fn=make_model,
            x_train=x,
            y_train=y,
            local_epochs=1,
            byzantine=True,
            attack_type="label_shuffling",
            deterministic_seed=3,
        )
        return honest + [bad]

    kwargs = dict(
        use_fhe=False, aggregator_name='fed_prox', aggregator_args={'mu': 0.1}, client_sampling_proportion=0.6, rounds=3
    )
    _, sequential = _run(test_data, 1, clients=clients(), **kwargs)
    _, parallel = _run(test_data, 3, clients=clients(), **kwargs)
    np.testing.assert_allclose(_flat(parallel), _flat(sequential), atol=1e-5)


@pytest.mark.fhe
def test_parallel_training_under_threshold_ckks(test_data):
    kwargs = dict(crypto_setting='threshold', fhe_scheme='threshold_ckks', threshold_parties=3)
    _, sequential = _run(test_data, 1, **kwargs)
    _, parallel = _run(test_data, 2, **kwargs)
    np.testing.assert_allclose(_flat(parallel), _flat(sequential), atol=1e-4)


def test_replicas_carry_no_model_or_key_material():
    client = make_clients(1)[0]
    client.encryption_service = object()
    client.key_shares = {0: object()}
    replica = client.training_replica()
    assert replica.model is None
    assert not hasattr(replica, 'encryption_service') and not hasattr(replica, 'key_shares')


def test_unpicklable_model_fn_is_rejected(test_data):
    clients = make_clients(2, model_fn=lambda: make_model())
    with pytest.raises(ValueError, match="module-level function"):
        CrypTFed(
            model_fn=make_model,
            clients=clients,
            test_data=test_data,
            use_fhe=False,
            num_rounds=1,
            enable_benchmarking=False,
            client_workers=2,
        ).run()


def test_client_workers_must_be_positive(test_data):
    with pytest.raises(ValueError, match="client_workers"):
        CrypTFed(model_fn=make_model, clients=make_clients(2), test_data=test_data, use_fhe=False, client_workers=0)
