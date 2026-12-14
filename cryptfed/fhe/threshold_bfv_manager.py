"""Threshold BFV manager (fixed-point encoding in integer_encoding)."""

from typing import Any

from .base_fhe_manager import BaseFHEManager
from .integer_encoding import ThresholdIntegerManager


class ThresholdBFVManager(ThresholdIntegerManager, BaseFHEManager):
    """Threshold BFV: the joint key comes from ThresholdChannel; `threshold` is the
    number of key shares fused at decryption (OpenFHE's noise estimates depend on it)."""

    SCHEME = 'bfv'

    def __init__(self, security_level: str = 'standard', benchmark_manager: Any = None, threshold: int = 1):
        super().__init__(security_level, benchmark_manager)
        self.cc = None
        self.joint_public_key = None
        self.threshold = threshold
        self._init_integer_params(mult_depth=3)
