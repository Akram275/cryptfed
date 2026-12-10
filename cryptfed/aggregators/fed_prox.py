from .base_aggregator import BaseAggregator
from .server_momentum import ServerMomentum
from typing import List, Any
import numpy as np
import time
import logging


class FedProx(BaseAggregator):
    """
    Server side of FedProx: weighted averaging, with optional server momentum.

    Reference: "Federated Optimization in Heterogeneous Networks" by Li et al. (2020)

    Note: This is a plaintext aggregator. With momentum, it needs the round's
    global model (passed by the orchestrator) because momentum acts on the
    model updates.
    """
    def __init__(self, momentum: float = 0.0, benchmark_manager: Any = None):
        """
        Args:
            momentum: Server-side momentum coefficient (0.0 = no momentum, typical range: 0.9-0.99)
        """
        super().__init__(benchmark_manager)
        self.momentum = momentum
        self._server_momentum = ServerMomentum(momentum) if momentum > 0.0 else None

    @property
    def velocity(self):
        return None if self._server_momentum is None else self._server_momentum.velocity

    @property
    def requires_plaintext_updates(self) -> bool:
        # Averaging is done with NumPy; with momentum=0 this used to return False
        # and then fail on ciphertexts under FHE.
        return True

    def aggregate(self, updates: List[np.ndarray], weights: List[float], global_model: np.ndarray = None,
                  **kwargs) -> np.ndarray:
        """
        Performs FedProx aggregation with optional server-side momentum.
        """
        if not updates:
            raise ValueError("Cannot aggregate an empty list of updates.")

        logging.getLogger(__name__).info(f"Starting FedProx aggregation of {len(updates)} updates (momentum={self.momentum})...")
        start_time = time.time()

        # Weighted average of updates
        total_weight = sum(weights)
        if total_weight == 0:
            # Fallback to uniform weighting
            weights = [1.0] * len(updates)
            total_weight = len(updates)

        weighted_update = np.zeros_like(np.asarray(updates[0], dtype=np.float64))
        for update, weight in zip(updates, weights):
            weighted_update += (weight / total_weight) * np.asarray(update, dtype=np.float64)

        if self._server_momentum is not None:
            if global_model is None:
                raise ValueError("FedProx with momentum needs the round's global_model.")
            new_global_model = self._server_momentum.step(weighted_update, np.asarray(global_model, dtype=np.float64))
        else:
            new_global_model = weighted_update

        duration = time.time() - start_time

        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'FedProx Aggregation Time', duration)

        logging.getLogger(__name__).info(f"FedProx aggregation finished in {duration:.4f}s.")
        return new_global_model
