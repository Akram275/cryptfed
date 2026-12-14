"""Server momentum (FedAvgM) shared by the aggregators that offer it."""

from typing import Optional

import numpy as np


class ServerMomentum:
    """Heavy-ball momentum on the global model updates.

    Reference: Hsu, Qi and Brown, "Measuring the Effects of Non-Identical
    Data Distribution for Federated Visual Classification", 2019. With
    delta = aggregated - previous global model:

        v <- beta * v + delta
        w <- previous + v

    Momentum is applied to model *updates*; applying it to the weights
    themselves (as FedProx did) makes the model grow like 1 / (1 - beta).
    """

    def __init__(self, beta: float):
        if not 0.0 <= beta < 1.0:
            raise ValueError("Momentum coefficient must be in [0, 1).")
        self.beta = beta
        self.velocity: Optional[np.ndarray] = None

    def step(self, aggregated: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Return the new global model previous + v after updating the velocity v."""
        delta = np.asarray(aggregated, dtype=np.float64) - np.asarray(previous, dtype=np.float64)
        self.velocity = delta if self.velocity is None else self.beta * self.velocity + delta
        return previous + self.velocity
