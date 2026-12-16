"""Interactive refresh (threshold CKKS): placement in the compiler, the protocol
round with the key holders, and rules deeper than one context."""

import random

import numpy as np
import pytest

from conftest import make_clients, make_model
from cryptfed import CrypTFed
from cryptfed.compiler import CompilationError, aggregation, approx, compile_aggregation, maximum, minimum
from cryptfed.compiler import compare
from cryptfed.compiler.integer import intervals
from cryptfed.compiler.ir import refresh_layers
from cryptfed.compiler.passes import base_domains
from cryptfed.compiler.passes import REFRESH_SPARE_LEVELS, place_refresh
from cryptfed.core.threshold_channel import KeyHoldersUnavailable, ThresholdChannel
from cryptfed.fhe.threshold_ckks_manager import ThresholdCKKSManager

RING = dict(ring_for_depth=lambda d: 32768 if d <= 12 else 65536 if d <= 25 else 131072)


@aggregation(value_bound=1.0)
def largest(r):
    m = r.clients[0].model
    for c in r.clients[1:]:
        m = maximum(m, c.model, domain=(-1, 1))
    return m


@aggregation(value_bound=1.0)
def median3(r):
    a, b, c = (x.model for x in r.clients[:3])
    lo, hi = minimum(a, b, domain=(-1, 1)), maximum(a, b, domain=(-1, 1))
    return maximum(lo, minimum(hi, c, domain=(-1, 1)), domain=(-1, 1))


@aggregation
def deep_polynomial(r):
    x = r.clients[0].model
    for _ in range(5):
        x = approx(np.tanh, x, domain=(-1, 1), degree=7)
    return x


def _bindings(n, P, seed=0):
    rng = np.random.default_rng(seed)
    return {f'client{i}.model': rng.uniform(-1, 1, P) for i in range(n)}


# ------------------------------------------------------------------ placement
@pytest.mark.parametrize("ctx", [8, 10, 16, 24])
def test_placement_keeps_the_function_and_the_level_contract(ctx):
    tracer, roots = largest.trace(8, 50)  # (4 values: only 24 levels deep)
    G = tracer.G
    ranges = intervals(G, roots, 1.0, 50, base_domains(G, roots))
    r, _ = compare.lower(G, roots, 'composite', ranges)
    assert max(G.depth(x) for x in r) > 30
    placed = place_refresh(G, r, ctx)
    assert placed is not None
    b = _bindings(8, 50)
    np.testing.assert_array_equal(G.eval_plain(placed, b)[0], G.eval_plain(r, b)[0])
    nodes = G.topo(placed)
    assert max(G.depth(n) for n in nodes) <= ctx
    refreshed = [G.args(n)[0] for n in nodes if G.op(n) == 'refresh']
    assert refreshed and all(G.depth(a) <= ctx - REFRESH_SPARE_LEVELS for a in refreshed)
    assert len(set(refreshed)) == len(refreshed)  # each value refreshed once


def test_placement_refuses_an_operation_deeper_than_the_budget():
    @aggregation
    def high_degree(r):
        return approx(np.tanh, r.clients[0].model, domain=(-1, 1), degree=63)  # one Chebyshev series

    prog = compile_aggregation(high_degree, 1, 10, **RING)
    G = prog.graph
    assert place_refresh(G, prog.roots, prog.depth - 1) is None  # budget < the series' depth
    assert place_refresh(G, prog.roots, prog.depth) == prog.roots  # fits: nothing to do


def test_refresh_rounds_group_independent_refreshes():
    prog = compile_aggregation(median3, 3, 10, refresh=True, **RING)
    G = prog.graph
    layers = refresh_layers(G, prog.roots)
    assert prog.counts['refresh_rounds'] == max(layers.values())
    assert prog.counts['refresh'] >= prog.counts['refresh_rounds'] >= 1


# ------------------------------------------------------------------ compiler
def test_deep_rules_need_threshold_ckks():
    # (the loop is balanced: 8 clients are 3 comparisons deep, 4 would fit)
    with pytest.raises(CompilationError, match="threshold_ckks"):
        compile_aggregation(largest, 8, 10, **RING)
    prog = compile_aggregation(largest, 8, 10, refresh=True, **RING)
    assert prog.needs_refresh and '+refresh@' in prog.pipeline
    assert prog.context_depth == prog.refresh_depth >= prog.depth
    assert 'refreshes in' in prog.explain()


def test_refresh_competes_with_a_larger_ring():
    # 5 nested degree-7 polynomials fit in a context without refresh; refreshing
    # makes the context, the ring and every operation smaller.
    plain = compile_aggregation(deep_polynomial, 1, 10, **RING)
    fresh = compile_aggregation(deep_polynomial, 1, 10, refresh=True, **RING)
    assert not plain.needs_refresh
    assert fresh.predicted_cost <= plain.predicted_cost


def test_in_session_the_context_depth_is_kept():
    prog = compile_aggregation(largest, 4, 10, refresh=True, context_depth=12, ring_dim=32768)
    assert prog.context_depth == 12 and prog.ring_dim == 32768
    assert all(prog.graph.depth(n) <= 12 for n in prog.graph.topo(prog.roots))


# ------------------------------------------------------------------ protocol
def _threshold(depth, parties=3):
    m = ThresholdCKKSManager()
    m.configure_ckks(depth, ring_dim=None)
    m.generate_crypto_context()
    holders = make_clients(parties)
    channel = ThresholdChannel(m.cc)
    m.set_joint_public_key(channel.collaborative_keygen(holders, with_sum_keys=True))
    return m, holders, channel


def _decrypt(m, holders, channel, chunks, P):
    return m.join_chunks([m.merge_decryption_shares(channel.collect_decryption_shares(holders, c)) for c in chunks], P)


def test_encrypted_maximum_of_four_clients_with_refreshes():
    n, P = 4, 1000
    probe = ThresholdCKKSManager()
    probe.configure_ckks(1, ring_dim=None)
    prog = compile_aggregation(largest, n, P, ring_for_depth=probe.ring_dim_for_depth, refresh=True)
    m, holders, channel = _threshold(prog.context_depth)
    b = _bindings(n, P, seed=1)
    enc = {k: m.encrypt(m.split_vector(v), 'x') for k, v in b.items()}
    out, _, stats = prog.run_encrypted(
        m.cc, m.slot_count, enc, refresh=lambda cts: channel.refresh(holders, cts, m.joint_public_key)
    )
    assert stats['refresh'] == prog.counts['refresh'] and stats['refresh_rounds'] == prog.counts['refresh_rounds']
    plain, _ = prog.run_plain(b)
    dec = _decrypt(m, holders, channel, out, P)
    np.testing.assert_allclose(dec, plain, atol=1e-5)
    exact = np.max(np.stack(list(b.values())), axis=0)
    assert np.max(np.abs(dec - exact)) < 2e-3
    with pytest.raises(RuntimeError, match="refresh function"):
        prog.run_encrypted(m.cc, m.slot_count, enc)


def test_refresh_needs_every_key_holder():
    m, holders, channel = _threshold(8)
    ct = m.encrypt(m.split_vector(np.ones(4)), 'x')[0]
    with pytest.raises(KeyHoldersUnavailable, match="needs 3 of the 3 key holders"):
        channel.refresh(holders[:2], [ct], m.joint_public_key)
    fresh = channel.refresh(holders, [ct], m.joint_public_key)[0]
    np.testing.assert_allclose(_decrypt(m, holders, channel, [fresh], 4), np.ones(4), atol=1e-5)


# ------------------------------------------------------------------ sessions
def _run(test_data, **kwargs):
    random.seed(0)
    orchestrator = CrypTFed(
        model_fn=make_model,
        clients=make_clients(3, deterministic_seed=1),
        test_data=test_data,
        num_rounds=1,
        enable_benchmarking=False,
        **kwargs,
    )
    return orchestrator, orchestrator.run()


def _flat(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


def test_coordinate_wise_median_session(test_data):
    _, plain = _run(test_data, use_fhe=False, custom_aggregation=median3)
    orchestrator, enc = _run(
        test_data,
        crypto_setting='threshold',
        threshold_parties=3,
        fhe_scheme='threshold_ckks',
        custom_aggregation=median3,
    )
    program = orchestrator.server.aggregator.last_program
    assert program.needs_refresh
    assert orchestrator.server.fhe_manager.mult_depth == program.context_depth
    assert orchestrator.server.aggregator.last_stats['refresh'] == program.counts['refresh']
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)


def test_single_key_session_refuses_a_rule_that_needs_refreshes(test_data):
    with pytest.raises(CompilationError, match="threshold_ckks"):
        _run(test_data, fhe_scheme='ckks', custom_aggregation=median3)


@pytest.mark.slow
def test_coordinate_wise_median_session_with_a_key_holder_offline(test_data):
    """2-of-3 threshold: refreshes and decryptions run without one key holder."""
    _, plain = _run(test_data, use_fhe=False, custom_aggregation=median3)
    random.seed(0)
    clients = make_clients(3, deterministic_seed=1)
    clients[2].online = False  # takes part in key generation only

    def refuse(*args, **kwargs):
        raise AssertionError("an offline key holder was asked for a share")

    clients[2].get_refresh_shares = clients[2].get_decryption_share = refuse
    orchestrator = CrypTFed(
        model_fn=make_model,
        clients=clients,
        test_data=test_data,
        num_rounds=1,
        enable_benchmarking=False,
        crypto_setting='threshold',
        threshold_parties=3,
        decryption_threshold=2,
        fhe_scheme='threshold_ckks',
        custom_aggregation=median3,
    )
    enc = orchestrator.run()
    assert orchestrator.server.aggregator.last_stats['refresh'] > 0
    assert clients[2].shamir_point is not None  # it holds a Shamir share of the key
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)
