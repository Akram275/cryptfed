"""The aggregation compiler: DSL checks, semantics of every optimised graph, and the
CKKS depth model against OpenFHE."""

import numpy as np
import pytest

from cryptfed.compiler import (
    CompilationError,
    aggregation,
    approx,
    compile_aggregation,
    divide_at_decryption,
    dot,
    mean,
    norm_sq,
    poly,
    sum_slots,
)
from cryptfed.compiler.program import _candidates
from cryptfed.fhe.ckks_manager import CKKSManager


@aggregation
def trust_fedavg(r, eta=0.5, kappa=0.5):
    g = r.global_model
    terms = []
    for c in r.clients:
        delta = c.model - g
        trust = approx(lambda t: np.exp(-4 * t), kappa * norm_sq(delta), domain=(0, 1))
        terms.append(c.weight / r.total_weight * trust * delta)
    return g + eta * sum(terms)


@aggregation
def fedavg(r):
    return sum(c.weight / r.total_weight * c.model for c in r.clients)


@aggregation
def normalised_trust(r):
    num, den = 0, 0
    for c in r.clients:
        t = poly(dot(c.model, r.global_model), [0.5, 0.3, -0.1, 0.02])
        num, den = num + t * c.model, den + t
    return divide_at_decryption(num, den)


@aggregation(metrics={'quality': 'encrypted', 'loss': 'plain'})
def quality_weighted(r):
    return sum((c.metric('quality') * c.weight / (1 + c['loss'])) * c.model for c in r.clients) / r.total_weight


@aggregation
def high_degree(r):
    return sum(approx(np.tanh, mean(c.model) * 4, domain=(-1, 1), degree=21) * c.model for c in r.clients)


def _bindings(n, P, seed=0, metrics=False):
    rng = np.random.default_rng(seed)
    b = {'global_model': rng.normal(0, 0.05, P)}
    for i in range(n):
        b[f'client{i}.model'] = b['global_model'] + rng.normal(0, 0.01, P)
        if metrics:
            b[f'client{i}.metric.quality'] = float(rng.uniform(0.5, 1))
    return b


# ------------------------------------------------------------------ DSL
def test_comparisons_and_branches_are_rejected():
    @aggregation
    def bad(r):
        c = r.clients[0]
        return c.model if norm_sq(c.model) > 1 else r.global_model

    with pytest.raises(CompilationError, match="cannot be used in"):
        compile_aggregation(bad, 2, 10)


def test_division_by_encrypted_value_points_to_alternatives():
    @aggregation
    def bad(r):
        return r.clients[0].model / norm_sq(r.clients[0].model)

    with pytest.raises(CompilationError, match="divide_at_decryption"):
        compile_aggregation(bad, 2, 10)


def test_rule_must_return_an_encrypted_vector():
    @aggregation
    def scalar(r):
        return norm_sq(r.clients[0].model)

    with pytest.raises(CompilationError, match="scalar"):
        compile_aggregation(scalar, 2, 10)


def test_sum_slots_refuses_a_vector_with_filled_padding():
    @aggregation
    def bad(r):
        shifted = r.clients[0].model + 1.0
        return sum_slots(shifted) * r.clients[0].model

    with pytest.raises(CompilationError, match="padding"):
        compile_aggregation(bad, 1, 10)


def test_undeclared_metric_is_reported():
    @aggregation
    def bad(r):
        return r.clients[0].metric('fairness') * r.clients[0].model

    with pytest.raises(CompilationError, match="was not declared"):
        compile_aggregation(bad, 1, 10)


def test_with_params_binds_keyword_arguments():
    slow = trust_fedavg.with_params(eta=0.1)
    b = _bindings(3, 50)
    fast_out = compile_aggregation(trust_fedavg, 3, 50).run_plain(b)[0]
    slow_out = compile_aggregation(slow, 3, 50).run_plain(b)[0]
    g = b['global_model']
    np.testing.assert_allclose(slow_out - g, (fast_out - g) / 5, rtol=1e-9, atol=1e-15)
    with pytest.raises(TypeError):
        trust_fedavg.with_params(nope=1)


# ------------------------------------------------------------------ semantics
def test_plain_evaluation_matches_numpy():
    n, P = 4, 300
    b = _bindings(n, P)
    weights = [10.0, 20.0, 30.0, 40.0]
    out, div = compile_aggregation(trust_fedavg, n, P, weights=weights).run_plain(b)
    g = b['global_model']
    expected = g + 0.5 * sum(
        w / sum(weights) * np.exp(-4 * 0.5 * np.sum((b[f'client{i}.model'] - g) ** 2)) * (b[f'client{i}.model'] - g)
        for i, w in enumerate(weights)
    )
    assert div is None
    np.testing.assert_allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("rule", [trust_fedavg, fedavg, normalised_trust, quality_weighted, high_degree])
def test_every_candidate_computes_the_same_function(rule):
    tracer, roots = rule.trace(3, 40)
    G = tracer.G
    b = _bindings(3, 40, metrics=True)
    ref = G.eval_plain(roots, b)
    for name, r, _ in _candidates(G, roots):
        out = G.eval_plain(r, b)
        for x, y in zip(out, ref):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12, err_msg=name)


def test_trust_rule_is_compiled_to_depth_5_on_the_smaller_ring():
    prog = compile_aggregation(trust_fedavg, 8, 65536)
    assert prog.traced_depth == 12
    assert prog.depth == 5
    assert prog.ring_dim == 16384
    assert 'poly[' in prog.pipeline
    text = prog.explain()
    assert 'depth           : 5 (as written: 12)' in text and 'max error' in text


def test_high_degree_polynomials_avoid_the_power_basis():
    prog = compile_aggregation(high_degree, 2, 100)
    assert not any(p in prog.pipeline for p in ('estrin', 'ps]'))
    assert any(c['unsafe'] for c in prog.candidates)


def test_context_depth_is_respected():
    with pytest.raises(CompilationError, match="needs multiplicative depth 5"):
        compile_aggregation(trust_fedavg, 2, 100, context_depth=4, ring_dim=16384)
    prog = compile_aggregation(trust_fedavg, 2, 100, context_depth=7, ring_dim=32768)
    assert prog.depth <= 7


# ------------------------------------------------------------------ OpenFHE
def _ckks(depth):
    m = CKKSManager()
    m.configure_ckks(depth, ring_dim=None)
    m.generate_crypto_context_and_keys()
    return m


def _encrypt_bindings(m, b):
    out = {}
    for k, v in b.items():
        if isinstance(v, float):
            out[k] = m.encrypt([np.array([v])], 'x')[0]
        else:
            out[k] = m.encrypt(m.split_vector(v), 'x')
    return out


@pytest.mark.parametrize(
    "rule,metrics", [(trust_fedavg, False), (normalised_trust, False), (quality_weighted, True), (high_degree, False)]
)
def test_encrypted_run_matches_plain_at_the_predicted_depth(rule, metrics):
    n, P = 3, 20000  # spans several ciphertexts
    b = _bindings(n, P, metrics=metrics)
    m_probe = CKKSManager()
    m_probe.configure_ckks(1, ring_dim=None)
    prog = compile_aggregation(rule, n, P, metric_values=[{'loss': 0.3}] * n, ring_for_depth=m_probe.ring_dim_for_depth)
    plain_model, plain_div = prog.run_plain(b)
    m = _ckks(prog.depth)
    model, div, stats = prog.run_encrypted(m.cc, m.slot_count, _encrypt_bindings(m, b))
    out = m.join_chunks(m.decrypt(model), P)
    np.testing.assert_allclose(out, plain_model, atol=1e-4 * max(1.0, np.abs(plain_model).max()))
    if prog.has_divisor:
        assert abs(m.decrypt_raw(div)[0] - plain_div) < 1e-4 * max(1.0, abs(plain_div))
    assert stats['relin'] <= stats['ctct']


@aggregation
def inverse_norm_weighted(r):
    return sum(
        approx(lambda t: 1 / np.sqrt(t), norm_sq(c.model), domain=(0.01, 9.0), degree=31) * c.model for c in r.clients
    )


def test_approx_keeps_a_chebyshev_series_when_the_power_basis_fails():
    # degree 31 on [0.01, 9]: the power-basis coefficients lose the polynomial to rounding
    rng = np.random.default_rng(0)
    X = [rng.normal(0, s, 100) for s in (0.05, 0.1, 0.2)]  # squared norms of about 0.25, 1 and 4
    prog = compile_aggregation(inverse_norm_weighted, 3, 100)
    out, _ = prog.run_plain({f'client{i}.model': x for i, x in enumerate(X)})
    cheb = np.polynomial.chebyshev.Chebyshev.interpolate(lambda t: 1 / np.sqrt(t), 31, domain=[0.01, 9.0])
    expected = sum(cheb(np.sum(x * x)) * x for x in X)
    np.testing.assert_allclose(out, expected, atol=1e-9)
    assert prog.counts['cheb'] == 3


def test_one_level_less_than_predicted_fails():
    prog = compile_aggregation(trust_fedavg, 2, 1000)
    b = _bindings(2, 1000)
    m = _ckks(prog.depth - 1)
    with pytest.raises(RuntimeError):
        model, _, _ = prog.run_encrypted(m.cc, m.slot_count, _encrypt_bindings(m, b))
        m.decrypt(model)


# ------------------------------------------------------------------ BFV / BGV
@aggregation(value_bound=0.25)
def damped_distance(r):
    g = r.global_model
    terms = [(1 - 0.5 * norm_sq(c.model - g)) * (c.model - g) for c in r.clients]
    return g + 0.37 * sum(terms) / r.num_clients


@aggregation(metrics={'quality': 'encrypted'}, value_bound=2.0)
def quality_normalised(r):
    return divide_at_decryption(
        sum(c.metric('quality') * c.model for c in r.clients), sum(c.metric('quality') for c in r.clients)
    )


def test_sample_count_weights_are_exact_fractions():
    prog = compile_aggregation(fedavg, 4, 1000, scheme='bfv', weights=[100, 250, 37, 900])
    assert prog.plan.max_const_error == 0.0 and prog.precision_bits == 16
    # sum_i w_i x_i at scale 2^16 * W: 16 + log2(1287) + log2(8) + sign bits
    assert prog.plan.scales[0] == 2**16 * 1287
    assert prog.plaintext_bits <= 34


def test_integer_plan_is_exact_and_close_to_the_real_rule():
    P = 500
    prog = compile_aggregation(damped_distance, 3, P, scheme='bfv')
    b = _bindings(3, P)
    s = 2**prog.precision_bits
    ints = {k: np.round(v * s).astype(np.int64) for k, v in b.items()}
    out = np.array(prog.plan.eval_int(ints)[0], dtype=np.float64) / prog.plan.scales[0]
    ref, _ = prog.run_plain(b)
    np.testing.assert_allclose(out, ref, atol=8 * 2.0**-prog.precision_bits)
    assert max(abs(int(x)) for x in prog.plan.eval_int(ints)[0]) < 2 ** (prog.plaintext_bits - 2)


def test_rules_that_need_rescaling_are_rejected_for_integer_schemes():
    with pytest.raises(CompilationError, match="does not fit BGV.*use CKKS"):
        compile_aggregation(trust_fedavg, 3, 1000, scheme='bgv')
    # Lower precision makes room: the compiler picks the finest that fits.
    prog = compile_aggregation(quality_normalised, 3, 1000, scheme='bgv')
    assert prog.precision_bits < 16 and prog.plaintext_bits <= 38


@pytest.mark.parametrize(
    "scheme,rule,metrics", [("bfv", damped_distance, False), ("bgv", quality_normalised, True), ("bgv", fedavg, False)]
)
def test_integer_encrypted_run_is_bit_exact(scheme, rule, metrics):
    from cryptfed.fhe import BFVManager, BGVManager

    n, P = 3, 12000  # spans two BFV ciphertexts
    prog = compile_aggregation(rule, n, P, scheme=scheme, weights=[3, 5, 8])
    m = BFVManager() if scheme == 'bfv' else BGVManager()
    m.configure_integer(
        prog.depth,
        plaintext_bits=prog.plaintext_bits,
        scale_bits=prog.precision_bits,
        value_bound=rule.value_bound,
        sum_keys=prog.uses_slot_sums,
    )
    m.generate_crypto_context_and_keys()
    b = _bindings(n, P, metrics=metrics)
    enc = {
        k: (m.encrypt_scalar(v, 'x')[0] if isinstance(v, float) else m.encrypt(m.split_vector(v), 'x'))
        for k, v in b.items()
    }
    model, div, _ = prog.run_encrypted(m.cc, m.slot_count, enc)
    s = 2**prog.precision_bits
    expected = prog.plan.eval_int(
        {k: (int(round(v * s)) if isinstance(v, float) else np.round(v * s).astype(np.int64)) for k, v in b.items()}
    )
    got = np.round(m.join_chunks(m.decrypt(model), P) * s).astype(np.int64)
    assert np.array_equal(got, np.array(expected[0], dtype=np.int64))
    if div is not None:
        assert round(m.decrypt_raw(div)[0] * s) == int(expected[1])


def _decay(width):
    @aggregation(value_bound=width)
    def decay(r):
        return approx(lambda t: np.exp(-t * 4 / width), r.clients[0].model, domain=(0, width))

    return decay


def test_power_basis_is_centred_on_off_centre_domains():
    # On [0, 16] the raw powers reach 16^7 = 2^28 (rounding errors of 1e-4),
    # the centred ones 8^7 = 2^21, below the interpolant's own error (9e-6).
    prog = compile_aggregation(_decay(16.0), 1, 100)
    assert prog.counts.get('cheb', 0) == 0 and prog.depth == 3
    # On [0, 64] even the centred powers are too large: a Chebyshev series.
    prog = compile_aggregation(_decay(64.0), 1, 100)
    assert prog.counts['cheb'] == 1


def test_centred_power_basis_stays_within_the_interpolation_error():
    width, P = 16.0, 4096
    prog = compile_aggregation(_decay(width), 1, P)
    x = np.linspace(0, width, P)
    plain, _ = prog.run_plain({'client0.model': x})
    m = _ckks(prog.depth)
    model, _, _ = prog.run_encrypted(m.cc, m.slot_count, _encrypt_bindings(m, {'client0.model': x}))
    out = m.join_chunks(m.decrypt(model), P)
    assert np.abs(out - plain).max() < 9.3e-6  # measured: 2.5e-6


def test_depth_bound_certifies_optimal_programs():
    from cryptfed.compiler.certificate import lower_bound

    assert lower_bound(4, True) == 2  # x^4 by two squarings
    assert lower_bound(4, False) == 3  # 0.3 x^4 needs one more level
    assert lower_bound(3, False) == 2  # (0.3 x) * x^2
    assert lower_bound(1, False) == 1
    prog = compile_aggregation(fedavg, 4, 100)
    assert prog.depth_bound == 1 and prog.depth_optimal
    assert 'depth-optimal' in prog.explain()
    prog = compile_aggregation(trust_fedavg, 8, 65536)
    assert (prog.degree, prog.depth_bound, prog.total_depth) == (15, 4, 5)
    assert not prog.depth_optimal and '1 level(s) above' in prog.explain()


@aggregation
def tripled_product(r):
    a, b = r.clients[0].model, r.clients[1].model
    return 3 * (a * b) - 2 * a


def test_integer_products_cost_no_level():
    prog = compile_aggregation(tripled_product, 2, 100)
    assert prog.depth == 1 and prog.depth_optimal
    b = _bindings(2, 100)
    out, _ = prog.run_plain(b)
    a, c = b['client0.model'], b['client1.model']
    np.testing.assert_allclose(out, 3 * a * c - 2 * a, rtol=1e-12)
    m = _ckks(prog.depth)
    model, _, stats = prog.run_encrypted(m.cc, m.slot_count, _encrypt_bindings(m, b))
    np.testing.assert_allclose(m.join_chunks(m.decrypt(model), 100), out, atol=1e-6)
    assert stats['ptct'] == 0
