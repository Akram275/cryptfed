"""Weighted FedAvg, compiled for the session's scheme."""
from typing import Any, Optional

from .compiled_aggregator import CompiledAggregator


class FedAvg(CompiledAggregator):
    """Weighted Federated Averaging (McMahan et al., 2017) under any scheme.

    The built-in names 'fedavg', 'ckks_fedavg' and 'integer_fedavg' (and
    'auto' under FHE) all use it. It runs the compiled rule
    cryptfed.compiler.fedavg, so the context is sized for it: depth 1 on
    the smallest secure ring under CKKS, and under BFV/BGV a plaintext
    modulus and fixed-point precision fitted to the clients' weights.

    Args:
        value_bound: Bound on |every model weight|. BFV/BGV reject larger
            values at encryption (raise it for models with large weights,
            e.g. batch-norm statistics, at some cost in precision).
        precision_bits: BFV/BGV fixed-point precision (None: the finest that
            fits, up to 16 bits).
    """

    def __init__(self, value_bound: float = 8.0, precision_bits: Optional[int] = None,
                 benchmark_manager: Any = None):
        from ..compiler.rules import fedavg_rule
        super().__init__(fedavg_rule(value_bound, precision_bits), benchmark_manager)
