"""Krum on CKKS ciphertexts, decrypting only the pairwise distances."""

from .base_aggregator import BaseAggregator
from .krum import resolve_krum_f, krum_scores
from typing import Any, Callable, List, Optional
import numpy as np
import time
import logging
import openfhe_numpy as onp


class SecureKrum(BaseAggregator):
    """
    Krum over CKKS-encrypted updates.

    Reference: "Machine Learning with Adversaries: Byzantine Tolerant Gradient
    Descent" by Blanchard et al. (2017).

    For every pair of clients the server computes ||x_i - x_j||^2
    homomorphically over the whole update (all ciphertext chunks: difference,
    square, slot sum). Only these scalars are decrypted, by the decryption
    parties (key-sharing clients or all threshold key holders), never by the
    server. Krum scores are computed from them and the server keeps the
    encrypted update of the selected client.

    Leakage, compared with encrypted FedAvg: the decryptors learn all pairwise
    squared distances, and the server learns which client was selected
    (it has to pick that ciphertext). Individual updates stay encrypted.

    CKKS only: squared distances at the BFV/BGV fixed-point scale overflow
    the 34-bit plaintext modulus.
    """

    supported_schemes = {"ckks", "threshold_ckks"}
    aggregates_whole_updates = True

    def __init__(self, f: Optional[int] = None, benchmark_manager: Any = None):
        """
        Args:
            f: Maximum number of Byzantine clients to tolerate. None picks the
               largest f allowed by n >= 2f + 3.
        """
        super().__init__(benchmark_manager)
        self.f = f
        self.selected_client_idx: Optional[int] = None  # position of the selected update in the round
        self.selected_client_id: Any = None  # its client id (when the server passes the ids)
        self.last_distances: Optional[np.ndarray] = None

    @property
    def requires_plaintext_updates(self) -> bool:
        return False

    def aggregate(self, updates: List[Any], weights: List[float], **kwargs) -> Any:
        raise TypeError("SecureKrum aggregates whole updates: use aggregate_updates().")

    @staticmethod
    def _squared_distance(update_a: List[Any], update_b: List[Any], cc: Any, slot_count: int) -> Any:
        total = None
        for chunk_a, chunk_b in zip(update_a, update_b):
            if not (isinstance(chunk_a, onp.FHETensor) and isinstance(chunk_b, onp.FHETensor)):
                raise TypeError("SecureKrum supports CKKS ciphertexts only.")
            diff = cc.EvalSub(chunk_a.data, chunk_b.data)
            chunk_sum = cc.EvalSum(cc.EvalMult(diff, diff), slot_count)
            total = chunk_sum if total is None else cc.EvalAdd(total, chunk_sum)
        return total

    def aggregate_updates(
        self,
        encrypted_updates: List[List[Any]],
        weights: List[float],
        cc: Any = None,
        slot_count: int = 0,
        decrypt_fn: Optional[Callable[[List[Any]], List[np.ndarray]]] = None,
        **kwargs,
    ) -> List[Any]:
        """
        Args:
            encrypted_updates: One list of ciphertext chunks per client.
            weights: Ignored (Krum selects one update).
            cc: The CryptoContext.
            slot_count: Number of slots per ciphertext.
            decrypt_fn: Decrypts a list of ciphertexts through the decryption
                parties and returns their slot vectors.
            client_ids (keyword, optional): Id of each update's client, in the
                same order, used to report which client was selected.

        Returns:
            The encrypted update (list of chunks) of the selected client.
        """
        if not encrypted_updates:
            raise ValueError("Cannot aggregate an empty list of updates.")
        if cc is None or not slot_count:
            raise ValueError("SecureKrum needs the CryptoContext and the slot count.")
        if decrypt_fn is None:
            raise ValueError(
                "SecureKrum needs decrypt_fn: the pairwise distances are decrypted by the "
                "decryption parties, never by the server."
            )

        n = len(encrypted_updates)
        f = resolve_krum_f(self.f, n)
        logging.getLogger(__name__).info(
            f"Starting Secure Krum aggregation of {n} updates, tolerating {f} Byzantine clients..."
        )
        start_time = time.time()

        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        encrypted_distances = [
            self._squared_distance(encrypted_updates[i], encrypted_updates[j], cc, slot_count) for i, j in pairs
        ]
        decrypted = decrypt_fn(encrypted_distances)
        distances = np.zeros((n, n))
        for (i, j), values in zip(pairs, decrypted):
            distances[i, j] = distances[j, i] = max(float(np.ravel(values)[0]), 0.0)

        scores = krum_scores(distances, f)
        selected_idx = int(np.argmin(scores))
        self.selected_client_idx, self.last_distances = selected_idx, distances
        # The updates arrive in the round's random sampling order, so the
        # position alone does not identify the client.
        client_ids = kwargs.get('client_ids')
        self.selected_client_id = client_ids[selected_idx] if client_ids else None

        duration = time.time() - start_time
        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Secure Krum Aggregation Time', duration)
            self.benchmark_manager.log_event(
                'Server', 'Secure Krum Selected Client', selected_idx, tags={'client_id': self.selected_client_id}
            )

        logging.getLogger(__name__).info(
            f"Secure Krum aggregation finished in {duration:.4f}s. "
            f"Selected update {selected_idx} (client {self.selected_client_id})."
        )
        return encrypted_updates[selected_idx]

    def get_selected_client_info(self) -> dict:
        """Position and client id of the update selected in the last round."""
        return {
            "selected_client_idx": self.selected_client_idx,
            "selected_client_id": self.selected_client_id,
            "algorithm": "Secure Krum",
        }
