"""The built-in FedAvg names run the compiled weighted-average rule."""

import numpy as np
import pytest

from cryptfed.compiler import compile_aggregation, fedavg, fedavg_rule


def test_fedavg_rule_is_the_weighted_mean():
    rng = np.random.default_rng(0)
    models = [rng.normal(size=50) for _ in range(4)]
    weights = [100, 300, 50, 550]
    prog = compile_aggregation(fedavg, 4, 50, weights=weights)
    out, divisor = prog.run_plain({f'client{i}.model': m for i, m in enumerate(models)})
    assert divisor is None and prog.depth == 1
    np.testing.assert_allclose(out, np.average(models, axis=0, weights=weights), atol=1e-12)


def test_fedavg_rule_takes_its_bounds():
    rule = fedavg_rule(value_bound=32.0, precision_bits=12)
    assert (rule.value_bound, rule.precision_bits) == (32.0, 12)


@pytest.mark.fhe
@pytest.mark.parametrize("scheme", ["ckks", "bfv"])
def test_auto_runs_the_compiled_fedavg(test_data, scheme):
    from cryptfed import CrypTFed
    from cryptfed.aggregators.fedavg import FedAvg
    from conftest import make_clients, make_model

    clients = make_clients(3)
    orch = CrypTFed(
        model_fn=make_model, clients=clients, test_data=test_data, use_fhe=True, fhe_scheme=scheme, num_rounds=1
    )
    model = orch.run()
    assert type(orch.server.aggregator) is FedAvg and orch.server.aggregator.last_program.depth == 1
    flat = lambda ws: np.concatenate([w.ravel() for w in ws])
    expected = np.average([flat(c.model.get_weights()) for c in clients], axis=0, weights=[c.weight for c in clients])
    np.testing.assert_allclose(flat(model.get_weights()), expected, atol=1e-4)


@pytest.mark.fhe
def test_user_defined_encrypted_aggregators_still_run_chunk_by_chunk(test_data, monkeypatch):
    from cryptfed import CrypTFed
    from cryptfed.aggregators import aggregator_registry
    from cryptfed.aggregators.base_aggregator import BaseAggregator
    from conftest import make_clients, make_model

    class KeepFirst(BaseAggregator):
        calls = 0

        @property
        def requires_plaintext_updates(self):
            return False

        def aggregate(self, updates, weights, cc=None, vec_len=0, **kwargs):
            assert cc is not None and vec_len > 0
            KeepFirst.calls += 1
            return updates[0]

    monkeypatch.setitem(aggregator_registry, "keep_first", KeepFirst)
    clients = make_clients(2)
    orch = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        use_fhe=True,
        fhe_scheme="ckks",
        aggregator_name="keep_first",
        num_rounds=1,
        client_sampling_proportion=1.0,
    )
    model = orch.run()
    assert KeepFirst.calls >= 1
    firsts = [np.concatenate([w.ravel() for w in c.model.get_weights()]) for c in clients]
    out = np.concatenate([w.ravel() for w in model.get_weights()])
    assert min(np.abs(out - f).max() for f in firsts) < 1e-4
