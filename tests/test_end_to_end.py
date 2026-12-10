"""End-to-end runs of the orchestrator for every crypto setting."""
import numpy as np
import pytest

from cryptfed import CrypTFed
from conftest import make_clients, make_model


def _run(test_data, **kwargs):
    clients = make_clients(kwargs.pop("n_clients", 3))
    orchestrator = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data,
                            num_rounds=kwargs.pop("num_rounds", 2), **kwargs)
    model = orchestrator.run()
    return orchestrator, model


def test_plaintext_fedavg(test_data):
    _, model = _run(test_data, use_fhe=False)
    assert len(model.get_weights()) == 4


@pytest.mark.fhe
@pytest.mark.parametrize("scheme", ["ckks", "bfv", "bgv"])
def test_single_key(test_data, scheme):
    _, model = _run(test_data, use_fhe=True, fhe_scheme=scheme)
    assert all(np.all(np.isfinite(w)) for w in model.get_weights())


@pytest.mark.fhe
@pytest.mark.parametrize("scheme", ["threshold_ckks", "threshold_bfv", "threshold_bgv"])
def test_threshold(test_data, scheme):
    _, model = _run(test_data, use_fhe=True, crypto_setting="threshold",
                    fhe_scheme=scheme, threshold_parties=2)
    assert all(np.all(np.isfinite(w)) for w in model.get_weights())
