"""Chunking of model vectors into ciphertexts and reconstruction."""
import numpy as np
import pytest

from cryptfed import CrypTFed
from conftest import make_clients, make_model


def big_model():
    # ~13k parameters: more than one ciphertext for every scheme used below.
    return make_model(hidden=1100)


def _session(scheme, crypto_setting):
    clients = make_clients(2, model_fn=big_model)
    orch = CrypTFed(model_fn=big_model, clients=clients, test_data=(None, None), use_fhe=True,
                    fhe_scheme=scheme, crypto_setting=crypto_setting, threshold_parties=2)
    orch.server.init_session(clients)
    for c in clients:
        c.connect_to_server(orch.server.get_public_context(), orch.server.fhe_manager)
    orch.server.initialize_encrypted_global_model()
    return orch


@pytest.mark.fhe
@pytest.mark.parametrize("scheme,setting", [
    ("ckks", "single_key"), ("bfv", "single_key"),
    ("threshold_ckks", "threshold"), ("threshold_bfv", "threshold"),
])
def test_reencrypted_model_roundtrip(scheme, setting):
    orch = _session(scheme, setting)
    n = sum(w.size for w in big_model().get_weights())
    vec = np.random.default_rng(0).uniform(-1, 1, n)
    orch.server.encrypt_and_set_model(vec)
    out = orch._decrypt_global_weights()
    np.testing.assert_allclose(np.concatenate([w.ravel() for w in out]), vec, atol=1e-4)


@pytest.mark.fhe
@pytest.mark.parametrize("scheme,setting", [
    ("ckks", "single_key"), ("bfv", "single_key"),
    ("threshold_ckks", "threshold"), ("threshold_bgv", "threshold"),
])
def test_initial_model_roundtrip(scheme, setting):
    orch = _session(scheme, setting)
    expected = np.concatenate([w.ravel() for w in orch.server._model_template.get_weights()])
    out = orch._decrypt_global_weights()
    np.testing.assert_allclose(np.concatenate([w.ravel() for w in out]), expected, atol=1e-4)
