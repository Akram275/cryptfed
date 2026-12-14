"""FedAvg with server momentum (FedAvgM) on top of compiled FedAvg."""

from typing import Any, Optional

import numpy as np

from .fedavg import FedAvg
from .server_momentum import ServerMomentum


class FedAvgMomentum(FedAvg):
    """FedAvg with server momentum (FedAvgM), under any scheme or in plaintext.

    The weighted average is computed by the compiled FedAvg rule. The
    momentum step then runs in the orchestrator's server_update hook on the
    decrypted aggregate, which keeps the multiplicative depth of the
    ciphertexts constant across rounds.

    Reference: Hsu, Qi and Brown, "Measuring the Effects of Non-Identical
    Data Distribution for Federated Visual Classification" (2019).
    """

    def __init__(
        self,
        mu: float = 0.9,
        value_bound: float = 8.0,
        precision_bits: Optional[int] = None,
        benchmark_manager: Any = None,
    ):
        super().__init__(value_bound, precision_bits, benchmark_manager)
        self.mu = mu
        self.momentum = ServerMomentum(mu)

    def server_update(self, aggregated: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Apply the momentum step to the decrypted aggregate."""
        return self.momentum.step(aggregated, previous)
