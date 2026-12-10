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
    orch = CrypTFed(model_fn=make_model, clients=clients, test_data=test_data, use_fhe=False,
                    aggregator_name="recording", num_rounds=2, client_sampling_proportion=0.5)
    orch.run()
    assert len(RecordingAggregator.calls) == 2
    ids, global_model = RecordingAggregator.calls[0]
    assert len(ids) == 2 and set(ids) <= {c.client_id for c in clients}
    initial = np.concatenate([w.ravel() for w in orch.server._model_template.get_weights()])
    assert global_model.shape == initial.shape
