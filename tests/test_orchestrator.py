"""Orchestrator-level behaviour."""
import numpy as np
import pytest

from cryptfed import CrypTFed
from conftest import make_clients, make_model


def test_run_returns_model_after_last_aggregation(test_data):
    clients = make_clients(3)
    orchestrator = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data,
                            use_fhe=False, num_rounds=2)
    model = orchestrator.run()
    server_weights = orchestrator.server.get_encrypted_global_model()
    for returned, aggregated in zip(model.get_weights(), server_weights):
        np.testing.assert_allclose(returned, aggregated)


@pytest.mark.fhe
def test_run_returns_decrypted_final_model_ckks(test_data):
    clients = make_clients(3)
    orchestrator = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data,
                            use_fhe=True, fhe_scheme="ckks", num_rounds=1)
    model = orchestrator.run()
    # The final model is the average of the client models of the last round.
    expected = np.mean([np.concatenate([w.ravel() for w in c.model.get_weights()]) for c in clients], axis=0)
    returned = np.concatenate([w.ravel() for w in model.get_weights()])
    np.testing.assert_allclose(returned, expected, atol=1e-4)
