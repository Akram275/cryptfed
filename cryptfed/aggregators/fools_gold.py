"""FoolsGold sybil defence on plaintext updates."""

from .base_aggregator import BaseAggregator
from typing import Any, Dict, List, Optional
import numpy as np
import time
import logging


class FoolsGold(BaseAggregator):
    """
    FoolsGold: down-weights groups of clients (sybils) whose update histories
    are unusually similar to each other.

    Reference: Fung, Yoon and Beschastnikh, "The Limitations of Federated
    Learning in Sybil Settings", RAID 2020 (Algorithm 1). For every client i
    the server keeps the sum H_i of its past updates (local model minus
    global model) and, each round:

      1. cs_ij = cosine(H_i, H_j) for i != j, v_i = max_j cs_ij
      2. pardoning: cs_ij *= v_i / v_j whenever v_j > v_i
      3. alpha_i = 1 - max_j cs_ij, clipped to [0, 1], divided by max alpha
      4. alpha_i = confidence * (ln(alpha_i / (1 - alpha_i)) + 0.5), clipped to [0, 1]

    The new global model is the global model plus the alpha-weighted average
    of the updates. Sample counts are ignored, as in the paper. FoolsGold
    targets colluding sybils: a single attacker is not singled out, but it
    is not rewarded either.

    Note: This requires plaintext updates, client identities and the global
    model each round, and keeps per-client state across rounds.
    """

    def __init__(self, memory_size: Optional[int] = None, confidence: float = 1.0, benchmark_manager: Any = None):
        """
        Args:
            memory_size: Number of recent updates kept in each client's history.
                None keeps the whole history, as in the paper.
            confidence: The kappa factor of the logit step.
        """
        super().__init__(benchmark_manager)
        if memory_size is not None and memory_size < 1:
            raise ValueError("memory_size must be None or >= 1.")
        self.memory_size = memory_size
        self.confidence = confidence
        self.client_history: Dict[str, List[np.ndarray]] = {}
        self.last_client_ids: List[str] = []
        self.last_weights: np.ndarray = np.array([])

    @property
    def requires_plaintext_updates(self) -> bool:
        return True

    def _history_vector(self, client_id: str) -> np.ndarray:
        return np.sum(self.client_history[client_id], axis=0)

    def _record(self, client_id: str, delta: np.ndarray):
        history = self.client_history.setdefault(client_id, [])
        history.append(delta.copy())
        if self.memory_size is not None and len(history) > self.memory_size:
            history.pop(0)

    def compute_weights(self, histories: np.ndarray) -> np.ndarray:
        """FoolsGold weights for a (num_clients, dim) matrix of update histories."""
        n = len(histories)
        if n == 1:
            return np.ones(1)
        norms = np.linalg.norm(histories, axis=1)
        safe = np.where(norms > 0, norms, 1.0)
        unit = histories / safe[:, None]
        cs = unit @ unit.T
        np.fill_diagonal(cs, -np.inf)
        cs[norms == 0, :] = 0.0
        cs[:, norms == 0] = 0.0
        np.fill_diagonal(cs, -np.inf)
        max_cs = np.max(cs, axis=1)

        # Pardoning: a client is not penalised for resembling a client that
        # resembles someone else even more.
        for i in range(n):
            for j in range(n):
                if i != j and max_cs[j] > max_cs[i] and max_cs[j] > 0:
                    cs[i, j] *= max_cs[i] / max_cs[j]

        alpha = np.clip(1.0 - np.max(cs, axis=1), 0.0, 1.0)
        if alpha.max() <= 0:
            return np.zeros(n)
        alpha = alpha / alpha.max()
        alpha[alpha == 1.0] = 0.99
        with np.errstate(divide="ignore"):
            alpha = self.confidence * (np.log(alpha / (1.0 - alpha)) + 0.5)
        alpha[np.isinf(alpha) & (alpha > 0)] = 1.0
        return np.clip(np.nan_to_num(alpha, neginf=0.0), 0.0, 1.0)

    def aggregate(
        self,
        updates: List[np.ndarray],
        weights: List[float],
        client_ids: Optional[List[str]] = None,
        global_model: np.ndarray = None,
        **kwargs,
    ) -> np.ndarray:
        """Update each client's history, compute the alphas and return the new
        global model; needs client_ids and global_model."""
        if not updates:
            raise ValueError("Cannot aggregate an empty list of updates.")
        if client_ids is None or global_model is None:
            raise ValueError("FoolsGold needs client_ids and the round's global_model to track update histories.")
        if len(client_ids) != len(updates):
            raise ValueError("Number of client_ids must match number of updates")

        logging.getLogger(__name__).info(f"Starting FoolsGold aggregation of {len(updates)} updates...")
        start_time = time.time()

        global_model = np.asarray(global_model, dtype=np.float64)
        deltas = [np.asarray(u, dtype=np.float64) - global_model for u in updates]
        for client_id, delta in zip(client_ids, deltas):
            self._record(client_id, delta)

        histories = np.stack([self._history_vector(cid) for cid in client_ids])
        alpha = self.compute_weights(histories)
        self.last_client_ids, self.last_weights = list(client_ids), alpha

        if alpha.sum() > 0:
            step = np.average(np.stack(deltas), axis=0, weights=alpha)
        else:
            logging.getLogger(__name__).warning("FoolsGold gave every client weight 0; keeping the global model.")
            step = np.zeros_like(global_model)
        new_global_model = global_model + step

        duration = time.time() - start_time
        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'FoolsGold Aggregation Time', duration)
            self.benchmark_manager.log_event('Server', 'FoolsGold Min Score', float(np.min(alpha)))
            self.benchmark_manager.log_event('Server', 'FoolsGold Max Score', float(np.max(alpha)))

        logging.getLogger(__name__).info(f"FoolsGold aggregation finished in {duration:.4f}s.")
        return new_global_model
