"""Single-key BFV manager (fixed-point encoding in integer_encoding)."""

from typing import Any

from .base_fhe_manager import BaseFHEManager
from .integer_encoding import SingleKeyIntegerManager


class BFVManager(SingleKeyIntegerManager, BaseFHEManager):
    """Single-key BFV: exact integer arithmetic on fixed-point encoded vectors."""

    SCHEME = 'bfv'

    def __init__(self, security_level: str = 'standard', benchmark_manager: Any = None):
        super().__init__(security_level, benchmark_manager)
        self.cc = None
        self._init_integer_params(mult_depth=2)
