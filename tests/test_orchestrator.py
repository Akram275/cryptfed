"""Orchestrator-level behaviour."""

import numpy as np
import pytest

from cryptfed import CrypTFed
from conftest import make_clients, make_data, make_model


def test_run_returns_model_after_last_aggregation(test_data):
    clients = make_clients(3)
    orchestrator = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data, use_fhe=False, num_rounds=2)
    model = orchestrator.run()
    server_weights = orchestrator.server.get_encrypted_global_model()
    for returned, aggregated in zip(model.get_weights(), server_weights):
        np.testing.assert_allclose(returned, aggregated)


@pytest.mark.fhe
def test_run_returns_decrypted_final_model_ckks(test_data):
    clients = make_clients(3)
    orchestrator = CrypTFed(
        model_fn=make_model, clients=clients, test_data=test_data, use_fhe=True, fhe_scheme="ckks", num_rounds=1
    )
    model = orchestrator.run()
    # The final model is the average of the client models of the last round.
    expected = np.mean([np.concatenate([w.ravel() for w in c.model.get_weights()]) for c in clients], axis=0)
    returned = np.concatenate([w.ravel() for w in model.get_weights()])
    np.testing.assert_allclose(returned, expected, atol=1e-4)


@pytest.mark.fhe
@pytest.mark.parametrize("scheme", ["ckks", "bfv", "bgv"])
def test_single_key_server_holds_no_secret_key(test_data, scheme):
    clients = make_clients(3)
    orchestrator = CrypTFed(
        model_fn=make_model, clients=clients, test_data=test_data, use_fhe=True, fhe_scheme=scheme, num_rounds=1
    )
    orchestrator.run()
    server_manager = orchestrator.server.fhe_manager
    assert not server_manager.has_secret_key
    assert getattr(server_manager, "keys", None) is None
    with pytest.raises(PermissionError):
        server_manager.decrypt(orchestrator.server.get_encrypted_global_model())
    # Clients share the key and can decrypt.
    assert all(c.encryption_service.has_secret_key for c in clients)
    clients[1].decrypt_model_chunks(orchestrator.server.get_encrypted_global_model())


@pytest.mark.fhe
@pytest.mark.parametrize("setting,scheme", [("single_key", "ckks"), ("threshold", "threshold_bfv")])
def test_plaintext_aggregator_under_fhe_requires_opt_in(test_data, setting, scheme):
    kwargs = dict(
        model_fn=make_model,
        test_data=test_data,
        use_fhe=True,
        fhe_scheme=scheme,
        crypto_setting=setting,
        threshold_parties=2,
        aggregator_name="median",
        num_rounds=1,
    )
    with pytest.raises(ValueError, match="allow_individual_decryption"):
        CrypTFed(clients=make_clients(3), **kwargs)
    # With the opt-in it runs (it used to crash in single-key mode).
    model = CrypTFed(clients=make_clients(3), allow_individual_decryption=True, **kwargs).run()
    assert all(np.all(np.isfinite(w)) for w in model.get_weights())


@pytest.mark.parametrize("use_fhe", [True, False])
def test_unknown_aggregator_raises_instead_of_disabling_fhe(test_data, use_fhe):
    with pytest.raises(ValueError, match="Unknown or unavailable aggregator"):
        CrypTFed(
            model_fn=make_model,
            clients=make_clients(2),
            test_data=test_data,
            use_fhe=use_fhe,
            aggregator_name="ckks_fedavgg",
        )


def test_server_update_hook_replaces_the_aggregated_model(test_data, monkeypatch):
    from cryptfed.aggregators import aggregator_registry
    from cryptfed.aggregators.plaintext_fedavg import PlaintextFedAvg

    class HalfStep(PlaintextFedAvg):
        def server_update(self, aggregated, previous):
            return previous + 0.5 * (aggregated - previous)

    monkeypatch.setitem(aggregator_registry, "half_step", HalfStep)
    clients = make_clients(2)
    orch = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        use_fhe=False,
        aggregator_name="half_step",
        num_rounds=1,
    )
    start = np.concatenate([w.ravel() for w in orch.server._model_template.get_weights()])
    model = orch.run()
    average = np.mean([np.concatenate([w.ravel() for w in c.model.get_weights()]) for c in clients], axis=0)
    returned = np.concatenate([w.ravel() for w in model.get_weights()])
    np.testing.assert_allclose(returned, start + 0.5 * (average - start), atol=1e-6)


@pytest.mark.fhe
def test_fhe_run_without_test_data():
    # DECRYPTING_MODEL -> ROUND_COMPLETE used to be a forbidden transition.
    model = CrypTFed(
        model_fn=make_model,
        clients=make_clients(2),
        test_data=(None, None),
        use_fhe=True,
        fhe_scheme="ckks",
        num_rounds=2,
    ).run()
    assert all(np.all(np.isfinite(w)) for w in model.get_weights())


@pytest.mark.fhe
def test_bandwidth_metric_is_the_serialized_ciphertext_size(test_data):
    import openfhe

    clients = make_clients(2)
    orch = CrypTFed(
        model_fn=make_model, clients=clients, test_data=test_data, use_fhe=True, fhe_scheme="bfv", num_rounds=1
    )
    orch.run()
    df = orch.server.benchmark_manager.get_benchmark_data()
    logged = df[df["metric"] == "Network Transfer Size"]["value"].tolist()
    m = orch.server.fhe_manager
    one = m.encrypt(m.split_vector(np.zeros(5)), "x")[0]
    assert len(logged) == 2
    assert all(abs(v - len(openfhe.Serialize(one, openfhe.BINARY))) < 0.01 * v for v in logged)


@pytest.mark.fhe
@pytest.mark.parametrize("scheme,setting", [("ckks", "single_key"), ("threshold_bfv", "threshold")])
def test_fhe_cost_breakdown_is_logged(test_data, scheme, setting):
    # The FHE_COMPUTATION profile promised encryption and decryption times that
    # were never logged.
    orch = CrypTFed(
        model_fn=make_model,
        clients=make_clients(3),
        test_data=test_data,
        use_fhe=True,
        fhe_scheme=scheme,
        crypto_setting=setting,
        num_rounds=2,
    )
    orch.run()
    df = orch.server.benchmark_manager.get_benchmark_data()
    counts = df.groupby("metric").size()
    assert counts["Key Generation Time"] == 1
    assert counts["Encryption Time"] == 3 * 2
    assert counts["Round Aggregation Time"] == 2 and counts["Round Time"] == 2
    assert counts["Decryption Time"] >= 2
    assert (df[df["metric"].str.endswith("Time")]["value"] >= 0).all()


def _sampled_ids(test_data, use_fhe, seed=5, rounds=3):
    clients = make_clients(6, deterministic_seed=1)
    trained = []
    for c in clients:
        original = c.execute_training_round

        def wrapped(weights, *args, _c=c, _f=original, **kwargs):
            trained.append(_c.client_id)
            return _f(weights, *args, **kwargs)

        c.execute_training_round = wrapped
    CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=(None, None),
        use_fhe=use_fhe,
        num_rounds=rounds,
        client_sampling_proportion=0.5,
        enable_benchmarking=False,
        seed=seed,
    ).run()
    return trained


def test_sampling_changes_between_rounds(test_data):
    # Clients with deterministic_seed reseed the global generators while
    # training. Sampling from them drew the same clients in every round
    # after the first.
    trained = _sampled_ids(test_data, False, rounds=5)
    rounds = [frozenset(trained[i : i + 3]) for i in range(3, len(trained), 3)]
    assert len(set(rounds)) > 1


@pytest.mark.fhe
def test_sampling_is_the_same_with_and_without_fhe(test_data):
    assert _sampled_ids(test_data, False) == _sampled_ids(test_data, True)


def test_sampling_follows_the_seed(test_data):
    assert _sampled_ids(test_data, False, seed=5) == _sampled_ids(test_data, False, seed=5)
    assert _sampled_ids(test_data, False, seed=5) != _sampled_ids(test_data, False, seed=6)


def test_attacks_do_not_touch_the_global_numpy_state():
    from cryptfed.core.federated_client import FederatedClient

    x, y = make_data(64)
    client = FederatedClient(
        client_id="c",
        model_fn=make_model,
        x_train=x,
        y_train=y,
        local_epochs=1,
        byzantine=True,
        attack_type="label_shuffling",
        deterministic_seed=3,
    )
    np.random.seed(0)
    expected = np.random.rand()
    np.random.seed(0)
    first = client._label_shuffling_attack(y)
    assert np.random.rand() == expected
    again = FederatedClient(
        client_id="c",
        model_fn=make_model,
        x_train=x,
        y_train=y,
        local_epochs=1,
        byzantine=True,
        attack_type="label_shuffling",
        deterministic_seed=3,
    )
    np.testing.assert_array_equal(first, again._label_shuffling_attack(y))
