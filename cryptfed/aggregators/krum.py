from .base_aggregator import BaseAggregator
from typing import List, Any, Optional
import numpy as np
import time
import logging


def resolve_krum_f(f: Optional[int], n: int) -> int:
    """Number of tolerated Byzantine clients for n updates.

    Krum's guarantee needs n >= 2f + 3 (so that each score sums n - f - 2 >= 1
    neighbour distances). f=None picks the largest such f.
    """
    if n < 3:
        raise ValueError(f"Krum needs at least 3 updates, got {n}.")
    if f is None:
        return (n - 3) // 2
    if f < 0:
        raise ValueError("f must be non-negative.")
    if n < 2 * f + 3:
        raise ValueError(f"Krum requires n >= 2f + 3, but got n={n}, f={f}")
    return f


def krum_scores(squared_distances: np.ndarray, f: int) -> np.ndarray:
    """Krum score of each update: sum of its n - f - 2 smallest squared distances to the others."""
    n = len(squared_distances)
    d = np.array(squared_distances, dtype=np.float64)
    np.fill_diagonal(d, np.inf)
    return np.sort(d, axis=1)[:, :n - f - 2].sum(axis=1)


def pairwise_squared_distances(updates: List[np.ndarray]) -> np.ndarray:
    x = np.stack([np.asarray(u, dtype=np.float64) for u in updates])
    sq = np.sum(x * x, axis=1)
    return np.maximum(sq[:, None] + sq[None, :] - 2.0 * x @ x.T, 0.0)

class Krum(BaseAggregator):
    """
    Implements the Krum aggregation algorithm, designed to be robust against 
    Byzantine attacks. Krum selects the update that is closest to its neighbors.
    
    Reference: "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent"
    by Blanchard et al. (2017)
    
    Note: This requires plaintext updates for distance computations.
    """
    def __init__(self, f: Optional[int] = None, benchmark_manager: Any = None):
        """
        Args:
            f: Maximum number of Byzantine clients the algorithm should tolerate.
               None picks the largest f allowed by n >= 2f + 3.
        """
        super().__init__(benchmark_manager)
        self.f = f
        self.selected_client_id = None  # client id of the last selected update

    @property
    def requires_plaintext_updates(self) -> bool:
        return True

    def aggregate(self, updates: List[np.ndarray], weights: List[float], **kwargs) -> np.ndarray:
        """
        Performs Krum aggregation by selecting the most central update.
        """
        if not updates:
            raise ValueError("Cannot aggregate an empty list of updates.")
        
        n = len(updates)
        f = resolve_krum_f(self.f, n)

        logging.getLogger(__name__).info(f"Starting Krum aggregation of {n} updates, tolerating {f} Byzantine clients...")
        start_time = time.time()

        scores = krum_scores(pairwise_squared_distances(updates), f)

        # Select the update with the smallest score. Updates arrive in the
        # round's sampling order, so map the position back to a client id.
        selected_idx = int(np.argmin(scores))
        new_global_model = updates[selected_idx]
        client_ids = kwargs.get('client_ids')
        self.selected_client_id = client_ids[selected_idx] if client_ids else None

        duration = time.time() - start_time

        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Krum Aggregation Time', duration)
            self.benchmark_manager.log_event('Server', 'Krum Selected Client', selected_idx,
                                             tags={'client_id': self.selected_client_id})

        logging.getLogger(__name__).info(f"Krum aggregation finished in {duration:.4f}s. "
                                         f"Selected update {selected_idx} (client {self.selected_client_id}).")
        return new_global_model