"""Order statistics over clients (sort, order_stat, median, trimmed_mean,
max_of, min_of): networks, semantics against numpy, and a threshold session."""

import itertools
import random

import numpy as np
import pytest

from conftest import make_clients, make_model
from cryptfed import CrypTFed
from cryptfed.compiler import (
    CompilationError,
    aggregation,
    compile_aggregation,
    max_of,
    maximum,
    median,
    min_of,
    minimum,
    norm_sq,
    order_stat,
    sort,
    trimmed_mean,
)
from cryptfed.compiler import compare, order
from cryptfed.compiler.integer import intervals
from cryptfed.compiler.order import batcher_network
from cryptfed.compiler.passes import base_domains

RING = dict(ring_for_depth=lambda d: 32768 if d <= 12 else 65536 if d <= 25 else 131072)


# ------------------------------------------------------------------ networks
@pytest.mark.parametrize("n", range(1, 13))
def test_batcher_network_sorts_every_zero_one_input(n):
    layers = batcher_network(n)
    for bits in itertools.product((0, 1), repeat=n):
        w = list(bits)
        for layer in layers:
            assert len({x for c in layer for x in c}) == 2 * len(layer)  # disjoint wires
            for i, j in layer:
                if w[i] > w[j]:
                    w[i], w[j] = w[j], w[i]
        assert w == sorted(bits)


def _lowered(rule, n, P, method='composite'):
    """Trace and lower the comparisons (no optimisation, no compile)."""
    tracer, roots = rule.trace(n, P)
    G = tracer.G
    ranges = intervals(G, roots, rule.value_bound, P, base_domains(G, roots))
    lowered, _ = compare.lower(G, roots, method, ranges)
    return tracer, G, roots, lowered


def test_median_of_ten_uses_the_pruned_network():
    # the fastest known 10-wire network, pruned: 7 layers instead of Batcher's 10
    rule = aggregation(lambda r: median([c.model for c in r.clients], domain=(-1, 1)), value_bound=1.0)
    tracer, G, roots, _ = _lowered(rule, 10, 4)
    assert any('27 compare-exchanges in 7 layers' in note for note in tracer.notes)
    assert sum(G.op(n) == 'abs' for n in G.topo(roots)) == 27


def _selects(n, outputs, layers):
    x = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    ref = np.sort(x, axis=1)
    for layer in layers:
        for i, j in layer:
            x[:, i], x[:, j] = np.minimum(x[:, i], x[:, j]), np.maximum(x[:, i], x[:, j])
    return all((x[:, k] == ref[:, k]).all() for k in outputs)


def test_fast_networks_sort_every_input():
    # 0-1 principle: a comparator network sorts every input iff it sorts every 0/1 input
    for n in order.FAST_NETWORKS:
        if n <= 16:
            assert _selects(n, range(n), order.fast_network(n)), n


@pytest.mark.parametrize("n", range(2, 15))
def test_pruned_networks_select_their_outputs(n):
    for outputs in ([0], [n - 1], [n // 2], [(n - 1) // 2, n // 2], list(range(n // 5, n - n // 5))):
        layers = order.pruned_network(n, outputs)
        assert _selects(n, outputs, layers), (n, outputs)
    assert order.network_depth(order.pruned_network(n, [n - 1])) == (n - 1).bit_length()


# ------------------------------------------------------------------ semantics
def _clients(n, P, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, P))
    X[1, : P // 4] = X[0, : P // 4]  # exact ties
    if n > 2:
        X[2, P // 4 : P // 2] = X[0, P // 4 : P // 2] + 1e-6  # near ties
    return X, {f'client{i}.model': X[i] for i in range(n)}


CASES = {
    'sort': (lambda r: sort([c.model for c in r.clients], domain=(-1, 1)), lambda X: list(np.sort(X, 0))),
    'median': (lambda r: median([c.model for c in r.clients], domain=(-1, 1)), lambda X: np.median(X, 0)),
    'trim1': (
        lambda r: trimmed_mean([c.model for c in r.clients], 1, domain=(-1, 1)),
        lambda X: np.sort(X, 0)[1:-1].mean(0),
    ),
    'trim20%': (
        lambda r: trimmed_mean([c.model for c in r.clients], 0.2, domain=(-1, 1)),
        lambda X: np.sort(X, 0)[int(0.2 * len(X)) : len(X) - int(0.2 * len(X))].mean(0),
    ),
    'second': (lambda r: order_stat([c.model for c in r.clients], 1, domain=(-1, 1)), lambda X: np.sort(X, 0)[1]),
    'top': (lambda r: order_stat([c.model for c in r.clients], -1, domain=(-1, 1)), lambda X: X.max(0)),
    'max_of': (lambda r: max_of([c.model for c in r.clients], domain=(-1, 1)), lambda X: X.max(0)),
    'min_of': (lambda r: min_of([c.model for c in r.clients], domain=(-1, 1)), lambda X: X.min(0)),
}


@pytest.mark.parametrize("n", [3, 4, 5, 8])
@pytest.mark.parametrize("name", list(CASES))
def test_order_statistics_match_numpy(name, n):
    if name == 'sort':
        fn = CASES[name][0]
        build = lambda r: sum(s * (k + 1) for k, s in enumerate(fn(r)))  # every rank, weighted
        ref = lambda X: sum(s * (k + 1) for k, s in enumerate(np.sort(X, 0)))
    else:
        build, ref = CASES[name]
    if name == 'trim1' and n < 3:
        pytest.skip()
    rule = aggregation(build, value_bound=1.0, name=name)
    X, b = _clients(n, 400, seed=n)
    for method in compare.METHODS:
        tracer, G, roots, lowered = _lowered(rule, n, 400, method)
        np.testing.assert_allclose(G.eval_plain(roots, b)[0], ref(X), atol=1e-12)  # exact semantics
        layers = len(batcher_network(n))
        weight = n * (n + 1) / 2 if name == 'sort' else 1
        err = np.max(np.abs(G.eval_plain(lowered, b)[0] - ref(X)))
        assert err <= weight * layers * 1e-3 * 1.0, (method, err)


def test_chains_written_as_loops_are_balanced():
    @aggregation(value_bound=1.0)
    def loop(r):
        m = r.clients[0].model
        for c in r.clients[1:]:
            m = maximum(m, c.model, domain=(-1, 1))
        return m

    @aggregation(value_bound=1.0)
    def tree(r):
        return max_of([c.model for c in r.clients], domain=(-1, 1))

    for n in (2, 5, 8):
        a, b = _lowered(loop, n, 10), _lowered(tree, n, 10)
        depth = lambda x: max(x[1].depth(r) for r in x[3])
        assert depth(a) == depth(b) == int(np.ceil(np.log2(n))) * depth(_lowered(loop, 2, 10))

    # different kinds, domains or precisions are not merged
    @aggregation(value_bound=1.0)
    def mixed(r):
        a, b, c = (x.model for x in r.clients[:3])
        return minimum(maximum(a, b, domain=(-1, 1)), c, domain=(-1, 1))

    X, bind = _clients(3, 50, 0)
    tracer, G, roots, _ = _lowered(mixed, 3, 50)
    np.testing.assert_allclose(G.eval_plain(roots, bind)[0], np.minimum(np.maximum(X[0], X[1]), X[2]))


def test_plain_operands_in_chains():
    @aggregation(value_bound=1.0)
    def floor_at_zero(r):
        m = 0.0
        for c in r.clients:
            m = maximum(m, c.model, domain=(-1, 1))
        return m

    X, b = _clients(4, 50, 1)
    tracer, G, roots, _ = _lowered(floor_at_zero, 4, 50)
    np.testing.assert_allclose(G.eval_plain(roots, b)[0], np.maximum(X.max(0), 0.0))


def test_median_of_scalars_selects_a_client_score():
    @aggregation(value_bound=1.0)
    def median_norm_weight(r):
        g = r.global_model
        s = median([norm_sq(c.model - g) for c in r.clients], domain=(0, 4))
        return g + s * 0.01 * sum(c.model - g for c in r.clients)

    rng = np.random.default_rng(0)
    P = 30
    b = {'global_model': rng.uniform(-0.1, 0.1, P)}
    for i in range(5):
        b[f'client{i}.model'] = b['global_model'] + rng.normal(0, 0.05, P) * (i + 1)
    prog = compile_aggregation(median_norm_weight, 5, P, refresh=True, **RING)
    out, _ = prog.run_plain(b)
    g = b['global_model']
    s = np.median([np.sum((b[f'client{i}.model'] - g) ** 2) for i in range(5)])
    ref = g + s * 0.01 * sum(b[f'client{i}.model'] - g for i in range(5))
    np.testing.assert_allclose(out, ref, atol=1e-4)


@pytest.mark.parametrize(
    "fn,message",
    [
        (lambda r: median([], domain=(-1, 1)), "at least one value"),
        (lambda r: median([1.0, 2.0]), "needs encrypted values"),
        (lambda r: median([r.clients[0].model, norm_sq(r.clients[1].model)]), "same shape"),
        (lambda r: trimmed_mean([c.model for c in r.clients], 2), "cannot remove 2"),
        (lambda r: trimmed_mean([c.model for c in r.clients], 0.6), "fraction"),
        (lambda r: order_stat([c.model for c in r.clients], 3), "out of range"),
    ],
)
def test_misuse(fn, message):
    with pytest.raises(CompilationError, match=message):
        compile_aggregation(aggregation(fn, value_bound=1.0), 3, 10, refresh=True, **RING)


# ------------------------------------------------------------------ session
@aggregation(value_bound=1.0)
def trimmed(r):
    return trimmed_mean([c.model for c in r.clients], 1, domain=(-1, 1))


def _flat(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


@pytest.mark.slow
def test_trimmed_mean_session_under_threshold_ckks(test_data):
    def run(**kw):
        random.seed(0)
        o = CrypTFed(
            model_fn=make_model,
            clients=make_clients(4, deterministic_seed=1),
            test_data=test_data,
            num_rounds=1,
            enable_benchmarking=False,
            custom_aggregation=trimmed,
            **kw,
        )
        return o, o.run()

    _, plain = run(use_fhe=False)
    orchestrator, enc = run(crypto_setting='threshold', threshold_parties=3, fhe_scheme='threshold_ckks')
    program = orchestrator.server.aggregator.last_program
    assert program.needs_refresh and any('trimmed_mean of 4 values' in n for n in program.notes)
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)
