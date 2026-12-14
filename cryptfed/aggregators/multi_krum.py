"""Multi-Krum on plaintext updates."""

from .base_aggregator import BaseAggregator
from typing import List, Any, Optional
from .krum import resolve_krum_f, krum_scores, pairwise_squared_distances
import numpy as np
import time
import logging


class MultiKrum(BaseAggregator):
    """
    Implements the Multi-Krum aggregation algorithm, an extension of Krum that
    averages the m best updates instead of selecting just one.

    Reference: "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent"
    by Blanchard et al. (2017)

    This rule needs every update in the clear. The compiler's smallest/select
    write it on ciphertexts (threshold CKKS).
    """

    def __init__(self, f: Optional[int] = None, m: Optional[int] = None, benchmark_manager: Any = None):
        """
        Args:
            f: Maximum number of Byzantine clients to tolerate. None picks the
               largest f allowed by n >= 2f + 3.
            m: Number of best updates to average. None defaults to n-f.
        """
        super().__init__(benchmark_manager)
        self.f = f
        self.m = m
        self.selected_client_ids: Optional[List[Any]] = None  # client ids of the last averaged updates

    @property
    def requires_plaintext_updates(self) -> bool:
        return True

    def aggregate(self, updates: List[np.ndarray], weights: List[float], **kwargs) -> np.ndarray:
        """
        Performs Multi-Krum aggregation by averaging the m best updates.
        """
        if not updates:
            raise ValueError("Cannot aggregate an empty list of updates.")

        n = len(updates)
        f = resolve_krum_f(self.f, n)
        # At most n - f updates can be honest, so never average more than that.
        m = n - f if self.m is None else min(self.m, n - f)
        if m <= 0:
            raise ValueError(f"Multi-Krum requires m > 0, but got m={m}")

        logging.getLogger(__name__).info(
            f"Starting Multi-Krum aggregation of {n} updates, tolerating {f} Byzantine clients, averaging {m} best..."
        )
        start_time = time.time()

        scores = krum_scores(pairwise_squared_distances(updates), f)

        # Select the m clients with the smallest scores
        selected_indices = np.argsort(scores)[:m]
        selected_updates = [updates[i] for i in selected_indices]
        client_ids = kwargs.get('client_ids')
        self.selected_client_ids = [client_ids[i] for i in selected_indices] if client_ids else None

        # Average the selected updates
        new_global_model = np.mean(selected_updates, axis=0)

        duration = time.time() - start_time

        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Multi-Krum Aggregation Time', duration)
            self.benchmark_manager.log_event(
                'Server',
                'Multi-Krum Selected Clients',
                len(selected_indices),
                tags={'client_id': ','.join(map(str, self.selected_client_ids or []))},
            )

        logging.getLogger(__name__).info(
            f"Multi-Krum aggregation finished in {duration:.4f}s. Averaged {m} best updates."
        )
        return new_global_model
