"""Encrypted Byzantine-robust rules (Bulyan, FLAME, FoolsGold) against exact
numpy references, evaluated on the compiled circuit without encryption."""

import numpy as np
import pytest

from cryptfed.aggregators.flame_byzantine import FlameByzantine
from cryptfed.aggregators.fools_gold import FoolsGold
from cryptfed.compiler import CompilationError, compile_aggregation
from cryptfed.compiler.rules import bulyan_rule, flame_rule, foolsgold_rule

RING = dict(ring_for_depth=lambda d: 32768 if d <= 12 else 65536 if d <= 25 else 131072)
P = 200


def _run(rule, X, g=None):
    n = len(X)
    b = {f'client{i}.model': X[i] for i in range(n)}
    if g is not None:
        b['global_model'] = g
    program = compile_aggregation(rule, n, X.shape[1], refresh=True, **RING)
    out, divisor = program.run_plain(b)
    return out if divisor is None else out / divisor


def _honest(n, seed, spread=0.01, scale=0.05):
    rng = np.random.default_rng(seed)
    direction = rng.normal(0, scale, P)
    return rng, direction, np.stack([direction + rng.normal(0, spread, P) for _ in range(n)])


# ------------------------------------------------------------------ Bulyan
def _bulyan_ref(X, f, tolerance):
    """Bulyan with the rule's tie semantics: the scores within tolerance / 4 of
    the (n - 2f)-th lowest are selected (the data keep clear of the soft band)."""
    n = len(X)
    dist = ((X[:, None] - X[None]) ** 2).sum(-1)
    scores = np.array([np.sort(np.delete(dist[i], i))[: n - f - 2].sum() for i in range(n)])
    kth = np.sort(scores)[n - 2 * f - 1]
    gap = scores - kth
    assert not np.any((gap > tolerance / 4) & (gap <= 3 * tolerance / 4)), "a score is in the soft band"
    selected = X[gap <= tolerance / 4]
    return np.sort(selected, 0)[f : len(selected) - f].mean(0), len(selected)


@pytest.mark.parametrize(
    "n,f,seed,tolerance,count",
    [
        (7, 1, 1, 1e-3, 5),
        pytest.param(11, 2, 11, 1e-3, 7, marks=pytest.mark.slow),
        (7, 1, 7, 1e-2, 6),  # a near tie admits 6
    ],
)
def test_bulyan_matches_its_reference(n, f, seed, tolerance, count):
    rng, direction, X = _honest(n, seed=seed)
    X[n - f :] = -3 * direction  # Byzantine: far from the honest updates
    ref, selected = _bulyan_ref(X, f, tolerance)
    assert selected == count
    out = _run(bulyan_rule(f, value_bound=1.0, distance_bound=20.0, tolerance=tolerance), X)
    np.testing.assert_allclose(out, ref, atol=2e-3)
    # the attackers are out: the result stays close to the honest direction
    assert np.abs(out - direction).max() < 0.05


def test_bulyan_needs_enough_clients():
    with pytest.raises(CompilationError, match="at least 7 clients"):
        compile_aggregation(bulyan_rule(1, 1.0, 4.0, 1e-3), 6, P, refresh=True, **RING)


# ------------------------------------------------------------------ FLAME
def _flame_ref(X, g, admitted):
    D = X - g
    norms = np.linalg.norm(D, axis=1)
    S = np.median(norms)
    clipped = D[admitted] * np.minimum(1.0, S / norms[admitted])[:, None]
    return g + clipped.mean(0)


def test_flame_admits_the_majority_and_clips_like_flame():
    n = 7
    rng, direction, X = _honest(n, seed=3, spread=0.02)
    X[2] = 3 * X[2]  # honest but large: clipped to the median norm
    X[5:] = -direction + rng.normal(0, 0.02, (2, P))  # opposite direction: filtered
    g = np.zeros(P)
    rule = flame_rule(value_bound=1.0, norm_range=(0.1, 3.0), tolerance=0.2)
    out = _run(rule, X, g)
    np.testing.assert_allclose(out, _flame_ref(X, g, list(range(5))), atol=2e-3)
    reference = FlameByzantine(noise_lambda=0.0, seed=0)
    plain = reference.aggregate(list(X), [1.0] * n, client_ids=list(range(n)), global_model=g)
    assert sorted(reference.last_admitted) == list(range(5))
    np.testing.assert_allclose(out, plain, atol=2e-3)


# ------------------------------------------------------------------ FoolsGold
def test_foolsgold_down_weights_sybils_like_foolsgold():
    n = 6
    rng = np.random.default_rng(4)
    g = np.zeros(P)
    X = rng.normal(0, 0.05, (n, P))  # honest clients: dissimilar updates
    sybil = rng.normal(0, 0.05, P)
    X[4], X[5] = sybil, sybil + rng.normal(0, 0.002, P)  # two near-identical sybils
    reference = FoolsGold(memory_size=1)
    plain = reference.aggregate(list(X), [1.0] * n, client_ids=[str(i) for i in range(n)], global_model=g)
    weights = reference.last_weights
    assert weights[4] < 0.1 and weights[5] < 0.1 and weights[:4].min() > 0.5
    rule = foolsgold_rule(value_bound=1.0, norm_range=(0.2, 2.0), similarity_floor=0.02, alpha_floor=0.5)
    out = _run(rule, X, g)
    np.testing.assert_allclose(out, plain, atol=0.05 * np.abs(plain).max())
