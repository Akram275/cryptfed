"""Fixed-point encoding shared by the exact schemes (BFV/BGV, single-key and threshold)."""
from typing import Any, List

import numpy as np


class IntegerEncodingMixin:
    """Quantize real vectors to integers mod p and decode them back.

    A value x is encoded as round(x * quantization_scale), centred in
    (-p/2, p/2]. Managers using this mixin must set `self.cc`,
    `self.slot_count` and `self.quantization_scale`.
    """

    def _quantize(self, chunk: np.ndarray) -> List[int]:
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
