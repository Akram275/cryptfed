"""The built-in FedAvg names run the compiled weighted-average rule."""
import numpy as np
import pytest

from cryptfed.compiler import compile_aggregation, fedavg, fedavg_rule


def test_fedavg_rule_is_the_weighted_mean():
    rng = np.random.default_rng(0)
    models = [rng.normal(size=50) for _ in range(4)]
    weights = [100, 300, 50, 550]
    prog = compile_aggregation(fedavg, 4, 50, weights=weights)
    out, divisor = prog.run_plain({f'client{i}.model': m for i, m in enumerate(models)})
    assert divisor is None and prog.depth == 1
    np.testing.assert_allclose(out, np.average(models, axis=0, weights=weights), atol=1e-12)


def test_fedavg_rule_takes_its_bounds():
    rule = fedavg_rule(value_bound=32.0, precision_bits=12)
    assert (rule.value_bound, rule.precision_bits) == (32.0, 12)
