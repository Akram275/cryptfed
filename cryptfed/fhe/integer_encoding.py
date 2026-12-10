"""Fixed-point encoding shared by the exact schemes (BFV/BGV, single-key and threshold)."""
from typing import Any, List

import numpy as np


class IntegerEncodingMixin:
    """Quantize real vectors to integers mod p and decode them back.

    A value x is encoded as round(x * quantization_scale), centred in
    (-p/2, p/2]. Managers using this mixin must set `self.cc`,
    `self.slot_count` and `self.quantization_scale`.

    Aggregation computes sum_i w_i * q(x_i) mod p with integer weights w_i, so
    the encoding is only exact while |x| * scale * sum_i w_i < p/2. The
    integer aggregator keeps sum_i w_i <= MAX_TOTAL_WEIGHT, and encryption
    rejects values outside +-max_abs_value, so a sum can never wrap around.
    """

    MAX_TOTAL_WEIGHT = 2 ** 11

    @property
    def max_abs_value(self) -> float:
        """Largest |x| that stays exact after a weighted aggregation."""
        p = self.cc.GetPlaintextModulus()
        return (p // 2) / (self.quantization_scale * self.MAX_TOTAL_WEIGHT)

    def _quantize(self, chunk: np.ndarray) -> List[int]:
        chunk = np.asarray(chunk, dtype=np.float64)
        largest = float(np.max(np.abs(chunk))) if chunk.size else 0.0
        if not np.isfinite(largest) or largest > self.max_abs_value:
            raise ValueError(
                f"Value {largest:.4g} is outside the exact range +-{self.max_abs_value:.4g} of "
                f"{type(self).__name__} (plaintext modulus {self.cc.GetPlaintextModulus()}, "
                f"scale {self.quantization_scale:g}); a weighted sum could wrap around mod p."
            )
        quantized = (np.asarray(chunk) * self.quantization_scale).round().astype(np.int64).tolist()
        if len(quantized) < self.slot_count:
            quantized.extend([0] * (self.slot_count - len(quantized)))
        return quantized

    def _decode(self, plaintext: Any) -> np.ndarray:
        plaintext.SetLength(self.slot_count)
        int_vector = np.array(plaintext.GetPackedValue(), dtype=np.int64)
        p = self.cc.GetPlaintextModulus()
        int_vector[int_vector > p // 2] -= p
        return int_vector.astype(np.float64) / self.quantization_scale
