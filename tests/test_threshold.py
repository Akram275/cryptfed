"""Dealer-free threshold (multiparty) key generation and decryption."""

import numpy as np
import openfhe
import pytest

from cryptfed import CrypTFed
from cryptfed.core.threshold_channel import KeyHoldersUnavailable
from conftest import make_clients, make_model

pytestmark = pytest.mark.fhe


def _session(scheme, n_parties=3, n_clients=4):
    clients = make_clients(n_clients)
    orch = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=(None, None),
        use_fhe=True,
        crypto_setting="threshold",
        fhe_scheme=scheme,
        threshold_parties=n_parties,
    )
    orch.setup_session()
    return orch


def _secret_keys_reachable_from(obj, seen=None, depth=0):
    """Find openfhe PrivateKey objects reachable through attributes/containers."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 4:
        return []
    seen.add(id(obj))
    if isinstance(obj, openfhe.PrivateKey):
        return [obj]
    found = []
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple, set)):
        children = list(obj)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("cryptfed"):
        children = list(vars(obj).values())
    else:
        children = []
    for child in children:
        if type(child).__module__.startswith("cryptfed.core.federated_client"):
            continue  # the server may reference clients; their shares are theirs
        found += _secret_keys_reachable_from(child, seen, depth + 1)
    return found


@pytest.mark.parametrize("scheme", ["threshold_ckks", "threshold_bfv", "threshold_bgv"])
def test_server_never_receives_a_secret_share(scheme):
    orch = _session(scheme)
    assert _secret_keys_reachable_from(orch.server) == []
    holders = orch.server.key_holders
    assert len(holders) == 3 and all(c.secret_key_share is not None for c in holders)
    # Non key holders have no share.
    assert all(c.secret_key_share is None for c in orch.clients if c not in holders)


@pytest.mark.parametrize("scheme", ["threshold_bfv", "threshold_bgv"])
def test_joint_relinearization_key_supports_products(scheme):
    orch = _session(scheme)
    m, cc = orch.server.fhe_manager, orch.server.fhe_manager.cc
    # The context is sized for the session's FedAvg, so scale x for x^2 at
    # scale^2 to stay below p/4.
    x = np.array([0.5, -1.0, 1.25, 0.25])
    x *= np.sqrt(m.plaintext_modulus / 4) / m.quantization_scale / np.abs(x).max()
    ct = m.encrypt(m.split_vector(x), "c")[0]
    prod = cc.EvalMult(ct, ct)
    out = orch._decrypt_and_reconstruct([prod], orch.server.key_holders)[:4]
    # Product of two values at scale s comes back at scale s^2 (decryption removes one s).
    np.testing.assert_allclose(out / m.quantization_scale, x * x, atol=1e-3)


@pytest.mark.parametrize("scheme", ["threshold_ckks", "threshold_bfv"])
def test_decryption_requires_every_key_holder(scheme):
    orch = _session(scheme)
    model = orch.server.get_encrypted_global_model()
    holders = orch.server.key_holders
    with pytest.raises(KeyHoldersUnavailable, match="needs 3 of the 3 key holders"):
        orch._decrypt_and_reconstruct(model, holders[:2])
    outsider = [c for c in orch.clients if c not in holders][0]
    with pytest.raises(ValueError, match="not key holders"):
        orch._decrypt_and_reconstruct(model, holders[:2] + [outsider])


def test_joint_keys_support_ckks_products_and_sums():
    orch = _session("threshold_ckks")
    m, cc = orch.server.fhe_manager, orch.server.fhe_manager.cc
    x = np.zeros(m.slot_count)
    x[:3] = [1.0, 2.0, 3.0]
    ct = m.encrypt(m.split_vector(x), "c")[0].data
    total = cc.EvalSum(cc.EvalMult(ct, ct), m.slot_count)
    out = orch._decrypt_and_reconstruct([total], orch.server.key_holders)
    assert abs(out[0] - 14.0) < 1e-4
