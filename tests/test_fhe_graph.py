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
