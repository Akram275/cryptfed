"""FHE computation graphs and graph-based aggregation."""
import numpy as np
import pytest

from cryptfed.core.fhe_graph import FHEComputationGraph, FHEGraphBuilder, FHEOperation, CommonGraphPatterns
from cryptfed.aggregators.modular_aggregator import GraphBasedAggregator
from cryptfed.core.payload import PayloadBuilder


def test_undeclared_variable_is_reported():
    graph = FHEGraphBuilder("typo", inputs=["update_0", "update_1"]).add("update_0", "updte_1", "out").build()
    valid, errors = graph.validate()
    assert not valid and any("updte_1" in e for e in errors)


def test_declared_graph_with_intermediates_is_valid():
    graph = (FHEGraphBuilder("ok", inputs=["a", "b", "c"])
             .multiply("a", "b", "t").add("t", "c", "out").build())
    assert graph.validate() == (True, [])
    assert graph.input_names == {"a", "b", "c"}


def test_inferred_inputs_exclude_intermediates():
    graph = FHEGraphBuilder("ok").multiply("a", "b", "t").add("t", "c", "out").build()
    assert graph.input_names == {"a", "b", "c"}


def test_duplicate_outputs_are_reported():
    graph = FHEGraphBuilder("dup").add("a", "b", "x").add("a", "b", "x").build()
    assert not graph.validate()[0]


def test_graph_aggregator_reports_missing_variables():
    graph = FHEGraphBuilder("g").add("update_0", "update_7", "aggregated_update").build()
    payloads = [PayloadBuilder(f"c{i}", 1).add_model_update(np.ones(3), encrypted=False).build() for i in range(2)]
    with pytest.raises(ValueError, match="update_7"):
        GraphBasedAggregator(graph).aggregate_payloads(payloads)


def test_depth_depends_on_scheme_and_operands():
    const_avg = FHEGraphBuilder("c").weighted_sum(["a", "b"], [0.5, 0.5], "out").build()
    assert const_avg.estimate_depth("ckks") == 1   # rescale after the plaintext product
    assert const_avg.estimate_depth("bfv") == 0
    var_avg = FHEGraphBuilder("v").weighted_sum(["a", "b"], ["wa", "wb"], "out").build()
    assert var_avg.estimate_depth("bfv") == 1
    scaled = FHEGraphBuilder("s").scalar_multiply("a", 0.1, "t").multiply("t", "b", "out").build()
    assert scaled.estimate_depth("ckks") == 2 and scaled.estimate_depth("bgv") == 1
    assert scaled.estimate_depth() == 2            # CKKS by default


def test_payload_items_are_exposed_as_name_index():
    payloads = []
    for i in range(2):
        b = PayloadBuilder(f"c{i}", 1).add_model_update(np.ones(2) * i, encrypted=False)
        b.add_statistic("fairness", 0.5 + i)
        payloads.append(b.build())
    variables = GraphBasedAggregator()._extract_variables(payloads)
    assert variables["fairness_0"] == 0.5 and variables["fairness_1"] == 1.5
    assert "0_fairness" not in variables


def _payloads(vectors, weights, fairness=None):
    out = []
    for i, (v, w) in enumerate(zip(vectors, weights)):
        b = PayloadBuilder(f"c{i}", w).add_model_update(np.asarray(v, dtype=float), encrypted=False)
        if fairness is not None:
            b.add_statistic("fairness", fairness[i])
        out.append(b.build())
    return out


def test_fedavg_pattern_returns_the_weighted_average():
    vectors, weights = [np.ones(3), np.zeros(3)], [300, 100]
    out = GraphBasedAggregator(CommonGraphPatterns.fedavg_pattern(2)).aggregate_payloads(_payloads(vectors, weights))
    np.testing.assert_allclose(out, np.full(3, 0.75))


def test_fairness_pattern_executes_and_normalises():
    vectors = [np.ones(2), np.zeros(2)]
    graph = CommonGraphPatterns.fairness_weighted_pattern(2)
    out = GraphBasedAggregator(graph).aggregate_payloads(_payloads(vectors, [1, 1], fairness=[0.9, 0.3]))
    np.testing.assert_allclose(out, np.full(2, 0.75))


@pytest.mark.fhe
def test_fedavg_graph_aggregator_end_to_end_ckks(test_data, monkeypatch):
    from cryptfed import CrypTFed
    from cryptfed.aggregators import aggregator_registry
    from conftest import make_clients, make_model
    monkeypatch.setitem(aggregator_registry, "graph", GraphBasedAggregator)
    clients = make_clients(3, use_payload_mode=True)
    orch = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data, use_fhe=True, fhe_scheme="ckks",
                    aggregator_name="graph", aggregator_args={"graph": CommonGraphPatterns.fedavg_pattern(3)},
                    num_rounds=1)
    model = orch.run()
    expected = np.mean([np.concatenate([w.ravel() for w in c.model.get_weights()]) for c in clients], axis=0)
    np.testing.assert_allclose(np.concatenate([w.ravel() for w in model.get_weights()]), expected, atol=1e-4)
