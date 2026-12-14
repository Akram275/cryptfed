"""Coordinate-wise median of plaintext updates."""

from .base_aggregator import BaseAggregator
from typing import List, Any
import numpy as np
import time
import logging


class FedMedian(BaseAggregator):
    """
    Coordinate-wise median of the client updates, robust to outliers
    (Yin et al., 2018). Weights are ignored.

    This rule needs every update in the clear. For an encrypted median, write
    the rule with cryptfed.compiler.median (CKKS, threshold mode), which
    evaluates a sorting network on ciphertexts.
    """

    def __init__(self, benchmark_manager: Any = None):
        super().__init__(benchmark_manager)

    @property
    def requires_plaintext_updates(self) -> bool:
        return True

    def aggregate(self, updates: List[np.ndarray], weights: List[float], **kwargs) -> np.ndarray:
        """
        Performs coordinate-wise median aggregation. Ignores weights.
        """
        if not updates:
            raise ValueError("Cannot aggregate an empty list of updates.")

        logging.getLogger(__name__).info(f"Starting median aggregation of {len(updates)} updates...")
        start_time = time.time()

        # Stack updates and compute coordinate-wise median
        stacked_updates = np.vstack(updates)
        new_global_model = np.median(stacked_updates, axis=0)

        duration = time.time() - start_time

        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Median Aggregation Time', duration)

        logging.getLogger(__name__).info(f"Median aggregation finished in {duration:.4f}s.")
        return new_global_model
