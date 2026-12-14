"""Standard aggregation rules written with the DSL.

These are the rules behind CrypTFed's built-in names: the server compiles
them like any custom aggregation, so they get a context sized for them
(weighted FedAvg runs at depth 1, on the smallest secure ring).
"""

from .dsl import Aggregation, aggregation


def fedavg_rule(value_bound: float = 8.0, precision_bits=None) -> Aggregation:
    """Weighted FedAvg (McMahan et al., 2017): sum_i (n_i / N) x_i.

    The weights are the clients' sample counts, which are public, so the
    rule is one plaintext product per client. value_bound bounds every model
    weight (BFV/BGV reject larger values at encryption) and precision_bits
    sets the BFV/BGV fixed-point precision (see @aggregation).
    """

    @aggregation(name='fedavg', value_bound=value_bound, precision_bits=precision_bits)
    def fedavg(r):
        return sum(c.weight / r.total_weight * c.model for c in r.clients)

    return fedavg


#: Weighted FedAvg with the default bounds (|weights| <= 8).
fedavg = fedavg_rule()
