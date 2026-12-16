"""Selection by score (Krum, Multi-Krum): argmin, smallest and select, and the
batching of the per-client score networks into packed ciphertexts."""

import numpy as np
import pytest

from conftest import make_clients
from cryptfed.compiler import (
    CompilationError,
    aggregation,
    argmin,
    compile_aggregation,
    median,
    norm_sq,
    select,
    smallest,
    sort,
)
from cryptfed.compiler import passes
from cryptfed.compiler.order import lower_networks
from cryptfed.core.threshold_channel import ThresholdChannel
from cryptfed.fhe.threshold_ckks_manager import ThresholdCKKSManager

RING = dict(ring_for_depth=lambda d: 32768 if d <= 12 else 65536 if d <= 25 else 131072)


def krum(f, multi=None, D=2.0, tol=0.05):
    """Krum (Blanchard et al., 2017) and Multi-Krum, written with the DSL."""

    @aggregation(value_bound=0.1, name='krum' if multi is None else 'multi_krum')
    def rule(r):
        cs, n = r.clients, r.num_clients
        d = {}
        for i in range(n):
            for j in range(i + 1, n):
                d[i, j] = d[j, i] = norm_sq(cs[i].model - cs[j].model)
        k = n - f - 2
        scores = [sum(sort([d[i, j] for j in range(n) if j != i], domain=(0, D))[:k]) for i in range(n)]
        if multi is None:
            w = argmin(scores, tol, domain=(0, k * D))
        else:
            w = smallest(scores, multi, tol, domain=(0, k * D))
        return select(w, [c.model for c in cs])

    return rule


def _clients(n, f, P, seed=0, spread=0.002):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 0.01, P)
    b = {f'client{i}.model': g + rng.normal(0, spread, P) for i in range(n)}
    for i in range(n - f, n):
        b[f'client{i}.model'] = -2 * g  # Byzantine: identical, far away
    X = np.stack([b[f'client{i}.model'] for i in range(n)])
    return X, b


def _scores(X, f):
    n = len(X)
    dist = ((X[:, None] - X[None]) ** 2).sum(-1)
    return np.array([np.sort(np.delete(dist[i], i))[: n - f - 2].sum() for i in range(n)])


def _weights_ref(s, threshold, tol):
    """1 below threshold - tol/4, 0 above threshold + tol/4 (None in between)."""
    return [1.0 if v <= threshold - tol / 4 else 0.0 if v >= threshold + tol / 4 else None for v in s]


# ------------------------------------------------------------------ batching
def test_score_networks_are_batched_and_extractions_merged():
    n, f = 10, 3
    tracer, roots = krum(f).trace(n, 20)
    G = tracer.G
    lowered, notes = lower_networks(G, passes.balance_sums(G, roots))
    assert any('10 networks of 9 values, batched in one ciphertext' in s for s in notes)
    ops = [G.op(x) for x in G.topo(lowered)]
    assert ops.count('pack') == 9 + 1  # the 9 wires, then the scores for the weights
    # one extraction per score (the 5 smallest distances are summed packed)
    # and one per weight
    assert ops.count('extract') == 2 * n
    assert 'netout' not in ops


# ------------------------------------------------------------------ semantics
@pytest.mark.parametrize("n,f", [(5, 1), (10, 3)])
def test_krum_selects_the_lowest_score(n, f):
    X, b = _clients(n, f, 300, seed=n, spread=0.004)
    s = _scores(X, f)
    prog = compile_aggregation(krum(f, tol=1e-4), n, 300, refresh=True, **RING)
    num, den = prog.run_plain(b)
    ref = _weights_ref(s, s.min() + 0.5e-4, 1e-4)
    assert None not in ref and sum(ref) == 1  # this draw has no near tie
    np.testing.assert_allclose(den, 1.0, atol=1e-3)
    np.testing.assert_allclose(num / den, X[int(np.argmin(s))], atol=1e-6)


def test_near_tied_scores_share_the_selection():
    n, f = 10, 3
    X, b = _clients(n, f, 300, seed=1)
    s = _scores(X, f)
    tol = 0.05  # honest scores differ by less than tol / 4
    prog = compile_aggregation(krum(f, tol=tol), n, 300, refresh=True, **RING)
    num, den = prog.run_plain(b)
    w = _weights_ref(s, s.min() + tol / 2, tol)
    assert w == [1.0] * (n - f) + [0.0] * f
    np.testing.assert_allclose(den, n - f, atol=1e-3)
    np.testing.assert_allclose(num / den, X[: n - f].mean(0), atol=1e-6)


def test_multi_krum_keeps_the_k_lowest_scores():
    n, f, k = 10, 3, 4
    X, b = _clients(n, f, 300, seed=2, spread=0.01)
    s = _scores(X, f)
    tol = 1e-3
    prog = compile_aggregation(krum(f, multi=k, tol=tol), n, 300, refresh=True, **RING)
    num, den = prog.run_plain(b)
    w = _weights_ref(s, np.sort(s)[k - 1] + tol / 2, tol)
    assert None not in w and sum(w) == k
    np.testing.assert_allclose(den, k, atol=1e-3)
    np.testing.assert_allclose(num / den, X[np.array(w) == 1].mean(0), atol=1e-6)


def test_median_of_scalars_runs_as_a_network_on_scalars():
    @aggregation(value_bound=0.1)
    def med_norm(r):
        s = median([norm_sq(c.model) for c in r.clients], domain=(0, 1))
        return r.global_model * s

    tracer, roots = med_norm.trace(5, 10)
    lowered, notes = lower_networks(tracer.G, roots)
    assert notes == ['a network of 5 values: 7 compare-exchanges in 6 layers'] or 'a network of 5' in notes[0]
    assert 'pack' not in [tracer.G.op(x) for x in tracer.G.topo(lowered)]


@pytest.mark.parametrize(
    "fn,message",
    [
        (
            lambda r: select(argmin([norm_sq(c.model) for c in r.clients], 0.1), [c.model for c in r.clients]),
            "needs domain",
        ),
        (
            lambda r: select(
                argmin([norm_sq(c.model) for c in r.clients], 0.0, domain=(0, 1)), [c.model for c in r.clients]
            ),
            "tolerance must be positive",
        ),
        (
            lambda r: select(argmin([c.model for c in r.clients], 0.1, domain=(0, 1)), [c.model for c in r.clients]),
            "compares scalars",
        ),
        (
            lambda r: select(
                smallest([norm_sq(c.model) for c in r.clients], 9, 0.1, domain=(0, 1)), [c.model for c in r.clients]
            ),
            "k must be between",
        ),
        (lambda r: select([], []), "one weight per value"),
    ],
)
def test_misuse(fn, message):
    with pytest.raises(CompilationError, match=message):
        compile_aggregation(aggregation(fn, value_bound=0.1), 3, 10, refresh=True, **RING)


# ------------------------------------------------------------------ encrypted
@pytest.mark.slow
def test_encrypted_krum_under_threshold_ckks():
    n, f, P = 5, 1, 300
    X, b = _clients(n, f, P, seed=4)
    rule = krum(f, tol=0.05)
    probe = ThresholdCKKSManager()
    probe.configure_ckks(1, ring_dim=None)
    prog = compile_aggregation(rule, n, P, ring_for_depth=probe.ring_dim_for_depth, refresh=True)
    m = ThresholdCKKSManager()
    m.configure_ckks(prog.context_depth, ring_dim=None)
    m.generate_crypto_context()
    holders = make_clients(3)
    channel = ThresholdChannel(m.cc)
    m.set_joint_public_key(channel.collaborative_keygen(holders, with_sum_keys=True))
    enc = {k: m.encrypt(m.split_vector(v), 'x') for k, v in b.items()}
    num, den, stats = prog.run_encrypted(
        m.cc, m.slot_count, enc, refresh=lambda cts: channel.refresh(holders, cts, m.joint_public_key)
    )
    dec = lambda c: m.merge_decryption_shares(channel.collect_decryption_shares(holders, c))
    out_den = dec(den)[0]
    out = m.join_chunks([dec(c) for c in num], P) / out_den
    plain_num, plain_den = prog.run_plain(b)
    assert abs(out_den - plain_den) < 1e-4 and abs(out_den - (n - f)) < 1e-3
    np.testing.assert_allclose(out, plain_num / plain_den, atol=1e-6)
