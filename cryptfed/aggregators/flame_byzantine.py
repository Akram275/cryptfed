"""FLAME backdoor defence on plaintext updates."""

from .base_aggregator import BaseAggregator
from typing import Any, List, Optional
import numpy as np
import time
import logging


class FlameByzantine(BaseAggregator):
    """
    FLAME backdoor defence.

    Reference: Nguyen et al., "FLAME: Taming Backdoors in Federated Learning",
    USENIX Security 2022. Each round:

      1. Filtering: HDBSCAN on the pairwise cosine distances of the updates
         (local model minus global model), with minimum cluster size n/2 + 1.
         Only the majority cluster is admitted; outliers are dropped.
      2. Clipping: S = median of the L2 norms of all updates; every admitted
         update is scaled by min(1, S / ||update||).
      3. Aggregation: the global model moves by the mean admitted update.
      4. Noising: Gaussian noise with standard deviation noise_lambda * S is
         added to the new global model (noise_lambda = 0.001 for image
         classification in the paper).

    Sample counts are ignored, as in the paper.

    Note: This requires plaintext updates and the round's global model.
    """

    def __init__(
        self,
        noise_lambda: float = 0.001,
        min_cluster_fraction: float = 0.5,
        seed: Optional[int] = None,
        benchmark_manager: Any = None,
    ):
        """
        Args:
            noise_lambda: Noise level relative to the clipping bound.
            min_cluster_fraction: The admitted cluster must hold more than this
                fraction of the clients (FLAME uses a majority, 0.5).
            seed: Seed of the noise generator.
        """
        super().__init__(benchmark_manager)
        if noise_lambda < 0:
            raise ValueError("noise_lambda must be non-negative.")
        self.noise_lambda = noise_lambda
        self.min_cluster_fraction = min_cluster_fraction
        self.rng = np.random.default_rng(seed)
        self.last_admitted: List[int] = []
        self.last_clipping_bound: float = 0.0

    @property
    def requires_plaintext_updates(self) -> bool:
        return True

    @staticmethod
    def _cosine_distances(deltas: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(deltas, axis=1)
        unit = deltas / np.where(norms > 0, norms, 1.0)[:, None]
        return np.clip(1.0 - unit @ unit.T, 0.0, 2.0)

    def _admitted(self, deltas: np.ndarray) -> List[int]:
        n = len(deltas)
        if n < 3:
            return list(range(n))
        from sklearn.cluster import HDBSCAN

        min_cluster_size = int(np.floor(n * self.min_cluster_fraction)) + 1
        labels = HDBSCAN(
            min_cluster_size=min_cluster_size, min_samples=1, metric="precomputed", allow_single_cluster=True
        ).fit_predict(self._cosine_distances(deltas))
        clustered = labels[labels >= 0]
        if clustered.size == 0:
            logging.getLogger(__name__).warning("FLAME found no majority cluster; admitting every update.")
            return list(range(n))
        majority = np.bincount(clustered).argmax()
        return [i for i in range(n) if labels[i] == majority]

    def aggregate(
        self, updates: List[np.ndarray], weights: List[float], global_model: np.ndarray = None, **kwargs
    ) -> np.ndarray:
        """Filter, clip, average and noise the updates (steps 1-4 above); needs global_model."""
        if not updates:
            raise ValueError("Cannot aggregate an empty list of updates.")
        if global_model is None:
            raise ValueError("FLAME needs the round's global_model to compute updates.")

        logging.getLogger(__name__).info(f"Starting FLAME aggregation of {len(updates)} updates...")
        start_time = time.time()

        global_model = np.asarray(global_model, dtype=np.float64)
        deltas = np.stack([np.asarray(u, dtype=np.float64) - global_model for u in updates])

        admitted = self._admitted(deltas)
        norms = np.linalg.norm(deltas, axis=1)
        clipping_bound = float(np.median(norms))
        scale = np.minimum(1.0, clipping_bound / np.where(norms > 0, norms, np.inf))
        clipped = deltas[admitted] * scale[admitted, None]

        new_global_model = global_model + clipped.mean(axis=0)
        if self.noise_lambda > 0:
            new_global_model = new_global_model + self.rng.normal(
                0.0, self.noise_lambda * clipping_bound, size=new_global_model.shape
            )

        self.last_admitted, self.last_clipping_bound = admitted, clipping_bound

        duration = time.time() - start_time
        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'FLAME Aggregation Time', duration)
            self.benchmark_manager.log_event('Server', 'FLAME Admitted Clients', len(admitted))
            self.benchmark_manager.log_event('Server', 'FLAME Clipping Bound', clipping_bound)

        logging.getLogger(__name__).info(
            f"FLAME aggregation finished in {duration:.4f}s. Admitted {len(admitted)}/{len(updates)} updates."
        )
        return new_global_model
