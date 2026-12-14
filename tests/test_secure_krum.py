"""Encrypted Krum."""

import numpy as np
import pytest

from cryptfed import CrypTFed
from cryptfed.aggregators.krum import krum_scores, pairwise_squared_distances
from conftest import make_clients, make_model

pytestmark = pytest.mark.fhe


def big_model():
    return make_model(hidden=1100)  # two CKKS ciphertexts per update


def _session(setting, scheme, f=1, n_clients=5):
    clients = make_clients(n_clients, model_fn=big_model)
    orch = CrypTFed(
        model_fn=big_model,
        clients=clients,
        test_data=(None, None),
        use_fhe=True,
        fhe_scheme=scheme,
        crypto_setting=setting,
        threshold_parties=2,
        aggregator_name="secure_krum",
        aggregator_args={"f": f},
        num_rounds=1,
    )
    orch.setup_session()
    return orch


@pytest.mark.parametrize("setting,scheme", [("single_key", "ckks"), ("threshold", "threshold_ckks")])
def test_secure_krum_matches_plaintext_krum_on_whole_updates(setting, scheme):
    orch = _session(setting, scheme)
    m = orch.server.fhe_manager
    n_params = sum(w.size for w in big_model().get_weights())
    rng = np.random.default_rng(0)
    center = rng.normal(size=n_params)
    vectors = [center + rng.normal(scale=0.1, size=n_params) for _ in range(4)]
    # An outlier that only differs in the second ciphertext: per-chunk Krum
    # could pick it for chunk 0.
    outlier = center.copy()
    outlier[m.chunk_size :] += 5.0
    vectors.append(outlier)
    payloads = [(m.encrypt(m.split_vector(v), f"c{i}"), 100) for i, v in enumerate(vectors)]

    ids = [f"client_{9 - i}" for i in range(len(vectors))]  # sampling order differs from ids
    orch.server.aggregate_and_update(payloads, client_ids=ids, decrypt_fn=orch._decrypt_values)

    expected = int(np.argmin(krum_scores(pairwise_squared_distances(vectors), 1)))
    assert orch.server.aggregator.selected_client_idx == expected
    assert orch.server.aggregator.selected_client_id == ids[expected]
    out = orch._decrypt_and_reconstruct(orch.server.get_encrypted_global_model())
    np.testing.assert_allclose(out, vectors[expected], atol=1e-4)
    np.testing.assert_allclose(
        orch.server.aggregator.last_distances, pairwise_squared_distances(vectors), rtol=1e-5, atol=1e-3
    )


def test_secure_krum_without_decryptors_raises():
    orch = _session("single_key", "ckks")
    m = orch.server.fhe_manager
    payloads = [(m.encrypt(m.split_vector(np.ones(3) * i), "c"), 1) for i in range(5)]
    with pytest.raises(ValueError, match="decrypt"):
        orch.server.aggregate_and_update(payloads)


def test_secure_krum_rejects_integer_schemes():
    with pytest.raises(ValueError, match="supports the schemes"):
        _session("single_key", "bfv")


def test_secure_krum_end_to_end():
    clients = make_clients(5)
    model = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=(None, None),
        use_fhe=True,
        fhe_scheme="ckks",
        aggregator_name="secure_krum",
        aggregator_args={"f": 1},
        num_rounds=2,
    ).run()
    assert all(np.all(np.isfinite(w)) for w in model.get_weights())
