"""Aggregator behaviour, independent of FHE."""

import numpy as np
import pytest

from cryptfed import CrypTFed
from cryptfed.aggregators.base_aggregator import BaseAggregator
from cryptfed.aggregators import aggregator_registry
from conftest import make_clients, make_model


class RecordingAggregator(BaseAggregator):
    calls = []

    @property
    def requires_plaintext_updates(self):
        return True

    def aggregate(self, updates, weights, client_ids=None, global_model=None, **kwargs):
        RecordingAggregator.calls.append((list(client_ids), None if global_model is None else global_model.copy()))
        return np.mean(updates, axis=0)


def test_plaintext_aggregators_receive_client_ids_and_global_model(test_data, monkeypatch):
    monkeypatch.setitem(aggregator_registry, "recording", RecordingAggregator)
    RecordingAggregator.calls = []
    clients = make_clients(4)
    orch = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        use_fhe=False,
        aggregator_name="recording",
        num_rounds=2,
        client_sampling_proportion=0.5,
    )
    orch.run()
    assert len(RecordingAggregator.calls) == 2
    ids, global_model = RecordingAggregator.calls[0]
    assert len(ids) == 2 and set(ids) <= {c.client_id for c in clients}
    initial = np.concatenate([w.ravel() for w in orch.server._model_template.get_weights()])
    assert global_model.shape == initial.shape


def _deltas(rng, n_honest, n_sybil, dim=50, sign_flippers=0):
    direction = rng.normal(size=dim)
    honest = [direction + rng.normal(scale=2.0, size=dim) for _ in range(n_honest)]
    sybil_dir = rng.normal(size=dim)
    sybils = [sybil_dir + rng.normal(scale=0.01, size=dim) for _ in range(n_sybil)]
    flippers = [-direction * 5 for _ in range(sign_flippers)]
    return honest + sybils + flippers


def test_foolsgold_suppresses_sybils_and_keeps_honest_clients():
    from cryptfed.aggregators.fools_gold import FoolsGold

    rng = np.random.default_rng(0)
    agg = FoolsGold()
    global_model = rng.normal(size=50)
    ids = [f"h{i}" for i in range(5)] + [f"s{i}" for i in range(3)]
    for _ in range(3):
        deltas = _deltas(rng, 5, 3)
        order = rng.permutation(len(ids))  # sampling order changes every round
        agg.aggregate(
            [global_model + deltas[k] for k in order],
            [1.0] * len(ids),
            client_ids=[ids[k] for k in order],
            global_model=global_model,
        )
    weights = dict(zip(agg.last_client_ids, agg.last_weights))
    assert all(weights[f"s{i}"] < 0.05 for i in range(3))
    assert all(weights[f"h{i}"] > 0.5 for i in range(5))


def test_foolsgold_does_not_reward_a_sign_flipper():
    # The previous implementation penalised every client similar to the others,
    # so honest clients dropped to the 0.1 floor while a sign-flipping attacker
    # (negative similarity) kept a weight of 1.0.
    from cryptfed.aggregators.fools_gold import FoolsGold

    rng = np.random.default_rng(1)
    agg = FoolsGold()
    global_model = np.zeros(50)
    deltas = _deltas(rng, 5, 0, sign_flippers=1)
    ids = [f"c{i}" for i in range(6)]
    agg.aggregate([global_model + d for d in deltas], [1.0] * 6, client_ids=ids, global_model=global_model)
    weights = dict(zip(agg.last_client_ids, agg.last_weights))
    assert weights["c5"] <= min(weights[f"c{i}"] for i in range(5)) + 1e-9


def test_foolsgold_requires_ids_and_global_model():
    from cryptfed.aggregators.fools_gold import FoolsGold

    with pytest.raises(ValueError):
        FoolsGold().aggregate([np.ones(3), np.zeros(3)], [1, 1])


def test_flame_excludes_a_minority_cluster_and_clips():
    from cryptfed.aggregators.flame_byzantine import FlameByzantine

    rng = np.random.default_rng(0)
    dim = 40
    direction = rng.normal(size=dim)
    honest = [direction + rng.normal(scale=0.3, size=dim) for _ in range(6)]
    backdoor_dir = rng.normal(size=dim)
    attackers = [10 * backdoor_dir + rng.normal(scale=0.1, size=dim) for _ in range(3)]
    global_model = rng.normal(size=dim)
    updates = [global_model + d for d in honest + attackers]
    agg = FlameByzantine(noise_lambda=0.0, seed=0)
    new = agg.aggregate(updates, [1.0] * 9, client_ids=[str(i) for i in range(9)], global_model=global_model)
    assert set(agg.last_admitted) == set(range(6))
    # Admitted updates are clipped to the median norm, so the step is at most that.
    median_norm = np.median([np.linalg.norm(d) for d in honest + attackers])
    assert np.linalg.norm(new - global_model) <= median_norm + 1e-9
    # The result points towards the honest direction, not the backdoor.
    step = new - global_model
    assert step @ direction > 0 and abs(step @ backdoor_dir) < abs(step @ direction)


def test_flame_adds_noise_proportional_to_clipping_bound():
    from cryptfed.aggregators.flame_byzantine import FlameByzantine

    rng = np.random.default_rng(1)
    global_model = np.zeros(20000)
    updates = [global_model + rng.normal(size=20000) for _ in range(5)]
    quiet = FlameByzantine(noise_lambda=0.0, seed=0).aggregate(
        updates, [1] * 5, client_ids=list("abcde"), global_model=global_model
    )
    noisy_agg = FlameByzantine(noise_lambda=0.01, seed=0)
    noisy = noisy_agg.aggregate(updates, [1] * 5, client_ids=list("abcde"), global_model=global_model)
    assert (
        abs(np.std(noisy - quiet) - 0.01 * noisy_agg.last_clipping_bound) < 0.1 * 0.01 * noisy_agg.last_clipping_bound
    )


def test_server_momentum_accumulates_deltas_not_weights():
    from cryptfed.aggregators.server_momentum import ServerMomentum

    m = ServerMomentum(0.5)
    w0 = np.array([10.0])
    w1 = m.step(np.array([11.0]), w0)  # delta 1 -> v=1
    w2 = m.step(w1 + 1.0, w1)  # delta 1 -> v=1.5
    np.testing.assert_allclose([w1[0], w2[0]], [11.0, 12.5])
    # Constant model (zero updates): momentum decays instead of growing.
    m = ServerMomentum(0.9)
    w = np.array([1.0])
    for _ in range(50):
        w = m.step(w, w)
    np.testing.assert_allclose(w, [1.0])


@pytest.mark.fhe
@pytest.mark.parametrize("use_fhe", [False, True])
def test_fedavgm_keeps_velocity_across_rounds(test_data, use_fhe):
    clients = make_clients(2)
    orch = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        use_fhe=use_fhe,
        fhe_scheme="ckks",
        aggregator_name="fedavgm",
        aggregator_args={"mu": 0.9},
        num_rounds=2,
    )
    orch.run()
    assert orch.server.aggregator.momentum.velocity is not None


def test_fedprox_momentum_does_not_blow_up_a_converged_model():
    # Old behaviour: v = 0.9 v + model, model = v, so a fixed point at w became
    # ~10 w after a few dozen rounds.
    from cryptfed.aggregators.fed_prox import FedProx

    agg = FedProx(momentum=0.9)
    w = np.full(5, 0.3)
    for _ in range(30):
        w = agg.aggregate([w.copy(), w.copy()], [1, 1], global_model=w)
    np.testing.assert_allclose(w, 0.3)


def _local_distance(mu, seed=0):
    from conftest import make_data
    from cryptfed.core.federated_client import FederatedClient
    import keras

    keras.utils.set_random_seed(seed)
    x, y = make_data(256, seed=seed)
    client = FederatedClient(
        "c", make_model, x, y, local_epochs=3, local_lr=0.05, proximal_mu=mu, deterministic_seed=seed
    )
    keras.utils.set_random_seed(seed)
    start = make_model().get_weights()
    client.execute_training_round(start)
    return np.linalg.norm(np.concatenate([(a - b).ravel() for a, b in zip(client.model.get_weights(), start)]))


def test_proximal_term_keeps_local_model_close_to_global():
    free, prox = _local_distance(0.0), _local_distance(10.0)
    assert prox < 0.6 * free


def test_fedprox_aggregator_configures_clients(test_data):
    clients = make_clients(2)
    clients[1].proximal_mu = 0.5  # an explicit client choice is kept
    CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        use_fhe=False,
        aggregator_name="fed_prox",
        aggregator_args={"mu": 0.1},
        num_rounds=1,
    ).run()
    assert clients[0].proximal_mu == 0.1 and clients[1].proximal_mu == 0.5


def test_krum_scoring_and_f_handling():
    from cryptfed.aggregators.krum import Krum, krum_scores, resolve_krum_f

    assert resolve_krum_f(None, 7) == 2  # automatic: largest f with n >= 2f + 3
    assert resolve_krum_f(0, 7) == 0  # f=0 is a real choice now
    with pytest.raises(ValueError):
        resolve_krum_f(2, 6)  # needs n >= 7
    # Squared distances on a line: points 0, 1, 2, 10. With f=0 each score sums n-f-2=2 neighbours.
    pts = np.array([0.0, 1.0, 2.0, 10.0])
    d = (pts[:, None] - pts[None, :]) ** 2
    np.testing.assert_allclose(krum_scores(d, 0), [1 + 4, 1 + 1, 1 + 4, 64 + 81])
    ups = [np.array([p]) for p in pts]
    np.testing.assert_allclose(Krum(f=0).aggregate(ups, [1] * 4), [1.0])


def test_multi_krum_averages_the_m_best():
    from cryptfed.aggregators.multi_krum import MultiKrum

    ups = [np.array([p]) for p in [0.0, 1.0, 2.0, 10.0, 11.0, 0.5, 1.5]]
    out = MultiKrum(f=2, m=3).aggregate(ups, [1] * 7)
    assert 0.0 <= out[0] <= 2.0


def test_krum_variants_report_client_ids_not_positions():
    from cryptfed.aggregators.krum import Krum
    from cryptfed.aggregators.multi_krum import MultiKrum
    from cryptfed.core.benchmark_manager import BenchmarkManager

    # Updates arrive in a shuffled order: position 1 belongs to client_7.
    ups = [np.array([10.0]), np.array([1.0]), np.array([0.0]), np.array([2.0])]
    ids = ['client_3', 'client_7', 'client_0', 'client_5']
    bm = BenchmarkManager()
    krum = Krum(f=0, benchmark_manager=bm)
    krum.aggregate(ups, [1] * 4, client_ids=ids)
    assert krum.selected_client_id == 'client_7'
    row = bm.get_benchmark_data().set_index('metric').loc['Krum Selected Client']
    assert (row['value'], row['client_id']) == (1.0, 'client_7')
    multi = MultiKrum(f=0, m=2)
    multi.aggregate(ups, [1] * 4, client_ids=ids)
    assert sorted(multi.selected_client_ids) == ['client_0', 'client_7']


def test_every_registered_aggregator_can_be_built():
    for name, cls in aggregator_registry.items():
        assert cls is not None, name
        cls()  # no registered aggregator is a stub that cannot be constructed


def test_byzantine_client_rejects_an_unknown_attack():
    from cryptfed.core.federated_client import FederatedClient

    x, y = np.zeros((32, 8), dtype='float32'), np.zeros(32)
    with pytest.raises(ValueError, match="attack_type"):
        FederatedClient("c", make_model, x, y, 1, byzantine=True, attack_type="sign_flip")
    FederatedClient("c", make_model, x, y, 1, attack_type="sign_flip")  # honest: ignored
