"""Interface shared by every aggregation rule."""

from abc import ABC, abstractmethod
from typing import List, Any
import numpy as np


class BaseAggregator(ABC):
    """Abstract base class for all aggregation strategies.

    A subclass declares whether it needs plaintext updates and implements
    aggregate(). Optional hooks used by the orchestrator: client_config()
    (settings sent to the clients, e.g. FedProx's mu), server_update()
    (applied to the decrypted aggregate, e.g. momentum) and
    supported_schemes (FHE schemes the rule accepts).
    """

    def __init__(self, benchmark_manager: Any = None):
        self.benchmark_manager = benchmark_manager

    @property
    @abstractmethod
    def requires_plaintext_updates(self) -> bool:
        """True if the rule must see each client update in the clear.

        Under FHE such a rule runs only with allow_individual_decryption=True,
        because every update is then decrypted before aggregation.
        """

    @property
    def is_interactive(self) -> bool:
        """True if aggregation needs extra rounds with the clients.

        Informational only: no built-in rule sets it and the orchestrator
        does not read it.
        """
        return False

    @abstractmethod
    def aggregate(self, updates: List[Any], weights: List[float], **kwargs: Any) -> Any:
        """
        Aggregates a list of client updates using a unified interface.

        Args:
            updates (List[Any]): Client model vectors (encrypted or plaintext).
            weights (List[float]): Corresponding plaintext weights.
            **kwargs: Passed by the server when available, as keywords:
                cc (the FHE CryptoContext), vec_len (the length of the model
                vector), client_ids and global_model. A rule reads the ones
                it needs and ignores the others.

        Returns:
            The aggregated model vector (a ciphertext under FHE).
        """
