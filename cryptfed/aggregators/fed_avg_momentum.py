"""FedAvg with server momentum (FedAvgM) on top of CKKS averaging."""
from .secure_ckks_fedavg import SecureCkksFedAvg
from .server_momentum import ServerMomentum
from typing import List, Any
import numpy as np
import openfhe_numpy as onp


class FedAvgMomentum(SecureCkksFedAvg):
    """
    FedAvg with server momentum (FedAvgM).

    The weighted average is computed homomorphically (CKKS) or in plaintext.
    The momentum step then runs in the orchestrator's server_update hook on
    the decrypted aggregate, which keeps the multiplicative depth of the
    ciphertexts constant across rounds.

    Reference: Hsu, Qi and Brown, "Measuring the Effects of Non-Identical
    Data Distribution for Federated Visual Classification" (2019).
    """
    supported_schemes = {"ckks", "threshold_ckks"}

    def __init__(self, mu: float = 0.9, benchmark_manager: Any = None):
        super().__init__(benchmark_manager)
        self.mu = mu
        self.momentum = ServerMomentum(mu)

    def aggregate(self, encrypted_updates: List[Any], weights: List[float], **kwargs) -> Any:
        if not all(isinstance(u, (onp.FHETensor, np.ndarray)) for u in encrypted_updates):
            raise TypeError("fedavgm supports CKKS ciphertexts or plaintext updates only.")
        return super().aggregate(encrypted_updates, weights, **kwargs)

    def server_update(self, aggregated: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Apply the momentum step to the decrypted aggregate."""
        return self.momentum.step(aggregated, previous)
