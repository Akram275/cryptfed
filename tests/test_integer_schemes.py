"""Exact (BFV/BGV) aggregation: quantization, weighting and overflow."""

import numpy as np
import pytest

from cryptfed.core.federated_server import FederatedServer
from conftest import make_clients, make_model

pytestmark = pytest.mark.fhe


def _server(scheme):
    server = FederatedServer(model_fn=make_model, use_fhe=True, fhe_scheme=scheme)
    key_holder = make_clients(1)[0]
    server.init_session([key_holder])
    server.key_holder_manager = key_holder.encryption_service  # test-only handle for decryption
    return server


@pytest.mark.parametrize("scheme", ["bfv", "bgv"])
def test_large_sample_counts_do_not_wrap(scheme):
    # 3 clients x 20000 samples with weights of 3.0: the old raw-count weighting
    # needed 3 * 2^16 * 60000 > p/2 and wrapped around to a negative average.
    server = _server(scheme)
    m = server.fhe_manager
    vec = np.full(10, 3.0)
    payloads = [(m.encrypt(m.split_vector(vec), f"c{i}"), 20000) for i in range(3)]
    server.aggregate_and_update(payloads)
    chunks = server.key_holder_manager.decrypt(server.get_encrypted_global_model())
    out = m.join_chunks(chunks, 10) / server.global_model_divisor
    np.testing.assert_allclose(out, vec, atol=1e-3)


@pytest.mark.parametrize("scheme", ["bfv", "bgv"])
def test_weighted_average_is_respected(scheme):
    server = _server(scheme)
    m = server.fhe_manager
    a, b = np.full(4, 1.0), np.full(4, -1.0)
    payloads = [(m.encrypt(m.split_vector(a), "a"), 300), (m.encrypt(m.split_vector(b), "b"), 100)]
    server.aggregate_and_update(payloads)
    out = (
        m.join_chunks(server.key_holder_manager.decrypt(server.get_encrypted_global_model()), 4)
        / server.global_model_divisor
    )
    np.testing.assert_allclose(out, np.full(4, 0.5), atol=1e-2)


@pytest.mark.parametrize("scheme", ["bfv", "bgv"])
def test_out_of_range_values_raise(scheme):
    m = _server(scheme).fhe_manager
    with pytest.raises(ValueError, match="range"):
        m.encrypt(m.split_vector(np.array([m.max_abs_value * 2])), "c")
