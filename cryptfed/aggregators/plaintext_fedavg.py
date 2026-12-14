"""Weighted federated averaging on plaintext updates (the no-FHE baseline)."""

from .base_aggregator import BaseAggregator
from typing import List
import numpy as np
import time


class PlaintextFedAvg(BaseAggregator):
    """
    Implements a non-secure, plaintext Federated Averaging algorithm.

    This aggregator performs a weighted average directly on unencrypted NumPy arrays.
    It serves as a performance baseline to measure the overhead of FHE.
    """

    @property
    def requires_plaintext_updates(self) -> bool:
        return True

    def aggregate(self, updates: List[np.ndarray], weights: List[float], **kwargs) -> np.ndarray:
        """
        Performs a simple weighted average on a list of plaintext model vectors.
        """
        if not updates or not weights:
            raise ValueError("Cannot aggregate empty lists.")
        if len(updates) != len(weights):
            raise ValueError("Number of updates must match the number of weights.")

        start_time = time.time()

        total_weight = sum(weights)
        if total_weight == 0:
            # Every client has weight 0: keep the first update rather than divide by 0.
            return updates[0]

        weighted_sum = np.zeros_like(updates[0], dtype=np.float64)

        for update, weight in zip(updates, weights):
            weighted_sum += update * weight

        averaged_model = weighted_sum / total_weight

        duration = time.time() - start_time

        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Plaintext Aggregation Time', duration, 'seconds')

        return averaged_model
