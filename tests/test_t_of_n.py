"""t-out-of-n threshold decryption with replicated key shares."""
import itertools
import random

import numpy as np
import openfhe
import pytest

from cryptfed import CrypTFed
from cryptfed.compiler import aggregation, compile_aggregation, maximum
from cryptfed.core.threshold_channel import (KeyHoldersUnavailable, ThresholdChannel, check_threshold,
                                             num_shares, replicated_shares)
from cryptfed.fhe.threshold_ckks_manager import ThresholdCKKSManager
from conftest import make_clients, make_model


# ------------------------------------------------------------------ the sharing
@pytest.mark.parametrize("n,t", [(2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (5, 3), (6, 4), (7, 4)])
def test_any_t_holders_cover_every_share_and_t_minus_1_miss_one(n, t):
    shares = replicated_shares(n, t)
    assert len(shares) == num_shares(n, t)
    for group in itertools.combinations(range(n), t):
        assert all(set(group) & set(holders) for holders in shares)
    for group in itertools.combinations(range(n), t - 1):
        assert any(not set(group) & set(holders) for holders in shares)
    # every key holder holds C(n-1, t-1) shares
    per_holder = [sum(i in holders for holders in shares) for i in range(n)]
    assert set(per_holder) == {num_shares(n - 1, t)}


def test_n_of_n_is_one_share_per_key_holder_in_order():
    assert replicated_shares(4, 4) == [(0,), (1,), (2,), (3,)]


@pytest.mark.parametrize("n,t,msg", [(3, 1, "single_key"), (3, 4, "between 2"), (1, None, "at least 2"),
                                     (12, 6, "replicated key shares")])
def test_invalid_thresholds_are_refused(n, t, msg):
    with pytest.raises(ValueError, match=msg):
        check_threshold(n, t)


def test_default_threshold_is_every_key_holder():
    assert check_threshold(4, None) == 4


def test_decryption_threshold_needs_threshold_mode():
    with pytest.raises(ValueError, match="only applies"):
        CrypTFed(model_fn=make_model, clients=make_clients(2), test_data=(None, None), use_fhe=True,
                 fhe_scheme="ckks", decryption_threshold=2)


def test_refresh_cost_grows_with_the_number_of_shares():
    @aggregation(value_bound=1.0)
    def max4(r):
        ms = [c.model for c in r.clients]
        return maximum(maximum(ms[0], ms[1], domain=(-1, 1)), maximum(ms[2], ms[3], domain=(-1, 1)),
                       domain=(-1, 1))
    few = compile_aggregation(max4, 4, 1024, refresh=3)
    many = compile_aggregation(max4, 4, 1024, refresh=35)
    assert few.needs_refresh
    assert many.predicted_cost > few.predicted_cost
    # with costlier refreshes the compiler refreshes less often (or not more)
    assert many.counts.get('refresh', 0) <= few.counts.get('refresh', 0)


# ------------------------------------------------------------------ sessions


def _session(scheme, n, t, n_clients=None):
    random.seed(0)
    orch = CrypTFed(model_fn=make_model, clients=make_clients(n_clients or n + 1), test_data=(None, None),
                    use_fhe=True, crypto_setting="threshold", fhe_scheme=scheme, threshold_parties=n,
                    decryption_threshold=t)
    orch.setup_session()
    return orch


@pytest.mark.fhe
@pytest.mark.parametrize("scheme", ["threshold_ckks", "threshold_bfv", "threshold_bgv"])
def test_every_t_subset_decrypts_and_smaller_ones_cannot(scheme):
    orch = _session(scheme, n=4, t=3)
    channel, holders = orch.server.threshold_channel, orch.server.key_holders
    assert channel.num_shares == 6 and orch.server.fhe_manager.threshold == 6
    assert all(len(c.key_shares) == 3 for c in holders)
    model = orch.server.get_encrypted_global_model()
    initial = np.concatenate([w.ravel() for w in orch.server._model_template.get_weights()])
    for group in itertools.combinations(holders, 3):
        np.testing.assert_allclose(orch._decrypt_and_reconstruct(model, list(group)), initial, atol=1e-3)
    with pytest.raises(KeyHoldersUnavailable, match="needs 3 of the 4"):
        orch._decrypt_and_reconstruct(model, holders[:2])


@pytest.mark.fhe
def test_offline_key_holders_are_skipped_until_too_few_remain():
    orch = _session("threshold_ckks", n=3, t=2)
    holders = orch.server.key_holders
    model = orch.server.get_encrypted_global_model()
    initial = np.concatenate([w.ravel() for w in orch.server._model_template.get_weights()])
    for down in holders:
        down.online = False
        np.testing.assert_allclose(orch._decrypt_and_reconstruct(model), initial, atol=1e-4)
        down.online = True
    holders[0].online = holders[1].online = False
    with pytest.raises(KeyHoldersUnavailable, match="needs 2 of the 3 key holders, but only 1"):
        orch._decrypt_and_reconstruct(model)


@pytest.mark.fhe
def test_no_t_minus_1_key_holders_hold_the_whole_key_and_the_server_holds_none():
    orch = _session("threshold_ckks", n=5, t=3, n_clients=6)
    holders, channel = orch.server.key_holders, orch.server.threshold_channel
    everything = set(range(channel.num_shares))
    for group in itertools.combinations(holders, 2):
        assert set().union(*(c.key_shares for c in group)) != everything
    for group in itertools.combinations(holders, 3):
        assert set().union(*(c.key_shares for c in group)) == everything
    outsider = [c for c in orch.clients if c not in holders][0]
    assert outsider.key_shares == {}
    assert not any(isinstance(v, openfhe.PrivateKey) for v in vars(orch.server).values())
    assert not any(isinstance(v, openfhe.PrivateKey) for v in vars(channel).values())


@pytest.mark.fhe
def test_refresh_with_a_key_holder_offline():
    m = ThresholdCKKSManager(threshold=num_shares(3, 2))
    m.configure_ckks(8, ring_dim=None)
    m.generate_crypto_context()
    holders = make_clients(3)
    channel = ThresholdChannel(m.cc)
    m.set_joint_public_key(channel.collaborative_keygen(holders, with_sum_keys=True, threshold=2))
    x = np.linspace(-1, 1, 16)
    ct = m.encrypt(m.split_vector(x), 'x')[0].data
    for _ in range(4):                       # use up levels (a refresh needs 4 unused ones)
        ct = m.cc.EvalMult(ct, 1.0)
    holders[2].online = False
    fresh = channel.refresh(None, [ct], m.joint_public_key)[0]
    assert fresh.GetLevel() < ct.GetLevel()
    holders[2].online, holders[0].online = True, False
    out = m.merge_decryption_shares(channel.collect_decryption_shares(None, fresh))[:16]
    np.testing.assert_allclose(out, x, atol=1e-4)


@pytest.mark.fhe
@pytest.mark.parametrize("scheme", ["threshold_ckks", "threshold_bfv"])
def test_training_session_survives_a_key_holder_dropout(test_data, scheme):
    random.seed(0)
    clients = make_clients(4)
    orch = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data, use_fhe=True,
                    crypto_setting="threshold", fhe_scheme=scheme, threshold_parties=3,
                    decryption_threshold=2, num_rounds=2)
    clients[1].online = False    # key generation needs everyone; it is offline from then on
    model = orch.run()
    assert all(np.all(np.isfinite(w)) for w in model.get_weights())
    assert clients[1].key_shares             # it was a key holder
