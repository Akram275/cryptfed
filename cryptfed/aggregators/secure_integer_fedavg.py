"""Weighted FedAvg on BFV/BGV ciphertexts, divided after decryption."""
from .base_aggregator import BaseAggregator
from typing import List, Any
import time
import numpy as np

class SecureIntegerFedAvg(BaseAggregator):
    """
    Weighted FedAvg for the exact schemes (BFV/BGV).

    Integer schemes cannot divide, so the server computes sum_i w_i * x_i with
    small integer weights w_i proportional to the clients' sample counts and
    the decryptors divide by sum_i w_i (exposed as `output_divisor`).

    Raw sample counts cannot be used as weights: with 2^16 fixed-point scale
    and a 34-bit plaintext modulus, 60000 samples already overflow for
    |x| > 2.2. Weights are therefore rescaled to sum to about WEIGHT_BUDGET,
    which bounds the sum (see IntegerEncodingMixin.max_abs_value). The
    relative rounding error on each client's weight is at most
    0.5 / (WEIGHT_BUDGET * share).
    """
    WEIGHT_BUDGET = 2 ** 10

    @property
    def requires_plaintext_updates(self) -> bool:
        return False

    @classmethod
    def integer_weights(cls, weights: List[float], max_total: int) -> List[int]:
        """Round the weights to integers of sum at most max_total, each at least 1."""
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("Total weight must be positive.")
        budget = min(cls.WEIGHT_BUDGET, max_total - len(weights))
        if budget < len(weights):
            raise ValueError(f"Too many clients ({len(weights)}) for the integer weight budget {max_total}.")
        # Every participating client keeps a weight of at least 1.
        int_weights = [max(1, int(round(w / total * budget))) for w in weights]
        if sum(int_weights) > max_total:
            raise ValueError(f"Integer weights {sum(int_weights)} exceed the budget {max_total}.")
        return int_weights

    def aggregate(self, encrypted_updates: List[Any], weights: List[float], cc: Any = None, vec_len: int = 0,
                  max_total_weight: int = None, **kwargs) -> Any:
        """Return sum_i w_i * x_i with integer weights w_i (see integer_weights).

        output_divisor is set to sum_i w_i, which the decryptors divide by.
        """
        if not encrypted_updates: raise ValueError("Cannot aggregate empty list.")
        if cc is None: raise ValueError("CryptoContext 'cc' is required.")
        if vec_len == 0: raise ValueError("Vector length 'vec_len' is required for this aggregator.")
        if max_total_weight is None:
            raise ValueError("'max_total_weight' (the FHE manager's MAX_TOTAL_WEIGHT) is required.")

        start_time = time.time()
        integer_weights = self.integer_weights(weights, max_total_weight)

        aggregated_sum = None
        for update, w in zip(encrypted_updates, integer_weights):
            weighted_update = cc.EvalMult(update, cc.MakePackedPlaintext([w] * vec_len))
            aggregated_sum = weighted_update if aggregated_sum is None else cc.EvalAdd(aggregated_sum, weighted_update)

        # The result is sum_i w_i * x_i: decryptors divide by this value.
        self.output_divisor = sum(integer_weights)

        duration = time.time() - start_time
        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Integer Weighted Avg Time', duration)
        return aggregated_sum
