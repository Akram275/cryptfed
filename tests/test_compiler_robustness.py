"""Regressions found by stress-testing the aggregation compiler: misuse of the DSL,
very large rounds, value ranges under CKKS, and BFV/BGV noise."""

import math

import numpy as np
import pytest

from cryptfed.aggregators.compiled_aggregator import CompiledAggregator
from cryptfed.compiler import (
    CompilationError,
    absolute,
    aggregation,
    approx,
    clip,
    compile_aggregation,
    divide_at_decryption,
    maximum,
    mean,
    norm_sq,
    poly,
    sign,
)

RING = dict(ring_for_depth=lambda d: 16384)


def _compile(fn, **kw):
    return compile_aggregation(aggregation(fn), 3, 10, **RING, **kw)


# ------------------------------------------------------------------ DSL misuse
@pytest.mark.parametrize(
    "fn,message",
    [
        (lambda r: np.exp(r.clients[0].model), "approx\\(np.exp"),
        (lambda r: np.sum(r.clients[0].model) * r.global_model, "sum_slots"),
        (lambda r: r.clients[0].model * np.sqrt(norm_sq(r.clients[0].model)), "approx\\(np.sqrt"),
        (lambda r: np.greater(r.clients[0].model, r.global_model) * r.global_model, "cannot be used in"),
        (lambda r: maximum(1.0, 2.0) * r.global_model, "at least one encrypted operand"),
        (lambda r: absolute(r.clients[0].model, precision=2.0), "precision must be between"),
        (lambda r: clip(r.clients[0].model, 1.0, -1.0), "lo < hi"),
        (lambda r: sign(r.clients[0].model, domain=(1, -1)), "lo < hi"),
        (lambda r: r.clients[0].model * float('inf'), "is inf"),
        (lambda r: r.clients[0].model + float('nan'), "is nan"),
        (lambda r: poly(r.clients[0].model, [1.0, float('nan')]), "coefficient of the rule is nan"),
        (lambda r: poly(r.clients[0].model, []), "at least one coefficient"),
        (lambda r: r.clients[0].model * 1j, "Complex"),
        (lambda r: approx(np.log, r.clients[0].model, domain=(-1, 1)), "not finite at -1"),
        (lambda r: sum(0.0 * c.model for c in r.clients), "constant 0"),
    ],
)
def test_misuse_gives_a_compilation_error(fn, message):
    with pytest.raises(CompilationError, match=message):
        _compile(fn)


def test_numpy_scalars_and_object_arrays_still_work():
    @aggregation
    def rule(r):
        w = np.asarray([c.weight for c in r.clients])
        w = w / w.sum()
        return sum(w[i] * c.model for i, c in enumerate(r.clients)) - np.float32(0.5) * np.mean(
            [c.model for c in r.clients]
        )

    p = compile_aggregation(rule, 3, 4, weights=[3.0, 5.0, 2.0], **RING)
    b = {f'client{i}.model': np.arange(4.0) + i for i in range(3)}
    W = np.array([3.0, 5.0, 2.0])
    expected = sum(W[i] / W.sum() * b[f'client{i}.model'] for i in range(3)) - 0.5 * np.mean(list(b.values()), 0)
    np.testing.assert_allclose(p.run_plain(b)[0], expected)


def test_approx_accepts_scalar_functions():
    p = _compile(lambda r: approx(math.exp, r.clients[0].model, domain=(0, 1)))
    x = np.linspace(0, 1, 10)
    np.testing.assert_allclose(p.run_plain({'client0.model': x})[0], np.exp(x), atol=1e-5)


def test_sizes_are_validated():
    with pytest.raises(ValueError, match="num_clients"):
        compile_aggregation(aggregation(lambda r: r.clients[0].model), 0, 10, **RING)
    with pytest.raises(ValueError, match="model_size"):
        compile_aggregation(aggregation(lambda r: r.clients[0].model), 3, 0, **RING)


# ------------------------------------------------------------------ scale
def test_thousands_of_clients_compile():
    # Python's sum() over the clients is a chain of additions as long as the
    # round; the compiler must not recurse along it.
    fedavg = aggregation(lambda r: sum(c.weight / r.total_weight * c.model for c in r.clients))
    p = compile_aggregation(fedavg, 2500, 100, **RING)
    assert p.depth == 1
    counts = [float(50 + (37 * i) % 6000) for i in range(2500)]
    p = compile_aggregation(fedavg, 2500, 100, scheme='bfv', weights=counts, ring_for_depth=lambda d, t: 16384)
    # Sample-count weights share the denominator W: exact, not rounded.
    assert p.plan.mode == 'exact' and p.plan.max_const_error == 0.0


def test_deep_integer_rules_are_rejected_not_crashing():
    # Fixed-point scales past the float range used to raise OverflowError.
    @aggregation(value_bound=1.0)
    def deep(r):
        x = r.clients[0].model
        for _ in range(12):
            x = 0.37 * x * x + 0.1
        return x

    with pytest.raises(CompilationError, match="does not fit BFV"):
        compile_aggregation(deep, 1, 10, scheme='bfv', ring_for_depth=lambda d, t: 16384)


# ------------------------------------------------------------------ choices
def test_declared_polynomial_ranges_bound_the_outputs():
    @aggregation
    def trust(r):
        g = r.global_model
        terms = [
            c.weight
            / r.total_weight
            * approx(lambda t: np.exp(-4 * t), 0.5 * norm_sq(c.model - g), domain=(0, 1))
            * (c.model - g)
            for c in r.clients
        ]
        return g + 0.5 * sum(terms)

    p = compile_aggregation(trust, 5, 100000, **RING)
    # |g| <= 8 and the trust is in [exp(-4), 1]: about 16, not 10^36.
    assert p.output_bound < 20 and p.range_levels == 0


def test_the_shallowest_of_equally_cheap_graphs_is_chosen():
    rule = aggregation(
        lambda r: r.clients[1].model - ((-(r.clients[0].model + r.clients[0].model) + 1.7) ** 3 - r.global_model)
    )
    p = compile_aggregation(rule, 2, 1, **RING)
    assert p.depth <= p.traced_depth


# ------------------------------------------------------------------ CKKS range
def test_ckks_spare_level_only_when_values_can_be_large():
    small = compile_aggregation(
        aggregation(lambda r: sum(c.weight / r.total_weight * c.model for c in r.clients)),
        3,
        10,
        weights=[600.0, 900.0, 300.0],
        **RING,
    )
    assert small.range_levels == 0
    # Raw sample counts times weights of magnitude <= 8: outputs up to ~10^4 * 8.
    large = compile_aggregation(
        aggregation(lambda r: sum(c.weight * c.model * c.model for c in r.clients)),
        3,
        10,
        weights=[6000.0, 9000.0, 3000.0],
        **RING,
    )
    assert large.range_levels == 1 and large.context_depth == large.depth + 1
    # A constant above 2^8 added at the last level.
    const = compile_aggregation(aggregation(lambda r: r.clients[0].model * r.clients[1].model + 1000.0), 3, 10, **RING)
    assert const.range_levels == 1


def test_large_constant_at_the_last_level_decrypts_correctly():
    from cryptfed.fhe import CKKSManager

    rule = aggregation(lambda r: r.clients[0].model * r.clients[1].model + 1350.0, value_bound=1.0)
    m = CKKSManager()
    agg = CompiledAggregator(rule)
    agg.prepare(2, 16, m)
    m.generate_crypto_context_and_keys()
    xs = [np.linspace(-1, 1, 16), np.linspace(1, -1, 16)]
    models = [m.encrypt(m.split_vector(x), 'c') for x in xs]
    out, _ = agg.run_round(models, [1.0, 1.0], ['a', 'b'], [{}, {}], None, 16, m)
    np.testing.assert_allclose(m.join_chunks(m.decrypt(out), 16), xs[0] * xs[1] + 1350.0, atol=1e-5)


def test_constant_product_after_constant_addition_decrypts_correctly():
    # (x + k) * c at the last level wraps modulo 2^10 once |k * c| > ~2^8.6,
    # although the result (~900) is far inside the range CKKS holds there.
    from cryptfed.fhe import CKKSManager

    small = compile_aggregation(
        aggregation(lambda r: (r.clients[0].model * r.clients[1].model + 0.1) * 2.0, value_bound=1.0), 2, 16, **RING
    )
    assert small.range_levels == 0
    rule = aggregation(lambda r: (r.clients[0].model * r.clients[1].model + 1.5) * 600.0, value_bound=1.0)
    m = CKKSManager()
    agg = CompiledAggregator(rule)
    program = agg.prepare(2, 16, m)
    assert program.range_levels == 1
    m.generate_crypto_context_and_keys()
    xs = [np.linspace(-1, 1, 16), np.linspace(1, -1, 16)]
    models = [m.encrypt(m.split_vector(x), 'c') for x in xs]
    out, _ = agg.run_round(models, [1.0, 1.0], ['a', 'b'], [{}, {}], None, 16, m)
    np.testing.assert_allclose(m.join_chunks(m.decrypt(out), 16), (xs[0] * xs[1] + 1.5) * 600.0, atol=1e-4)


def test_addition_across_levels_after_a_large_constant_decrypts_correctly():
    # Estrin evaluation of a polynomial with large coefficients: the last
    # addition brings (x * 4635 - 1346) to the last level by a scale
    # adjustment, which wrapped the constant (result off by 1024).
    from cryptfed.fhe import CKKSManager

    def rule(r):
        x = r.clients[0].model
        return (628.0 * x - 3494.0) * (x * x) * (x * x) + (7910.0 * x - 8830.0) * (x * x) + (4635.0 * x - 1346.0)

    rule = aggregation(rule, value_bound=1.0)
    m = CKKSManager()
    agg = CompiledAggregator(rule)
    program = agg.prepare(1, 64, m)
    assert program.range_levels == 1
    m.generate_crypto_context_and_keys()
    x = np.linspace(-1, 1, 64)
    out, _ = agg.run_round([m.encrypt(m.split_vector(x), 'c')], [1.0], ['a'], [{}], None, 64, m)
    expected = (628 * x - 3494) * x**4 + (7910 * x - 8830) * x**2 + (4635 * x - 1346)
    np.testing.assert_allclose(m.join_chunks(m.decrypt(out), 64), expected, atol=1e-3)


def test_constant_carried_through_a_ciphertext_product_decrypts_correctly():
    # Estrin: (3133.696 x + 3618.368) * x^4 at depth 3 still carries the added
    # 3618 when the last addition adjusts it to depth 4 (result off by 1024).
    from cryptfed.fhe import CKKSManager

    coeffs = [1.038, 11.974, 83.656, 381.848, 1226.0, 2615.488, 3618.368, 3133.696, 1547.52, 331.264]

    rule = aggregation(lambda r: poly(r.clients[0].model, coeffs), value_bound=1.0)
    m = CKKSManager()
    agg = CompiledAggregator(rule)
    program = agg.prepare(1, 512, m)
    assert program.range_levels == 1, program.explain()
    m.generate_crypto_context_and_keys()
    x = np.linspace(-1, 1, 512)
    out, _ = agg.run_round([m.encrypt(m.split_vector(x), 'c')], [1.0], ['a'], [{}], None, 512, m)
    np.testing.assert_allclose(
        m.join_chunks(m.decrypt(out), 512), np.polynomial.polynomial.polyval(x, coeffs), atol=1e-3
    )


def test_product_with_a_constant_shifted_weight_decrypts_correctly():
    # weight * (4 - loss) carries an added constant into its product with the
    # model, one level deeper: without a spare level the worst case (outputs
    # ~6e4, inside the plain value range) decrypted to garbage.
    from cryptfed.fhe import CKKSManager

    rule = aggregation(
        lambda r: divide_at_decryption(
            sum(c.weight * (4.0 - c.metric('loss')) * c.model for c in r.clients),
            sum(c.weight * (4.0 - c.metric('loss')) for c in r.clients),
        ),
        metrics={'loss': 'encrypted'},
        value_bound=4.0,
    )
    n, size = 8, 64
    weights = [100.0 + 37 * i for i in range(n)]
    m = CKKSManager()
    agg = CompiledAggregator(rule)
    program = agg.prepare(n, size, m, weights=weights)
    assert program.range_levels == 1
    m.generate_crypto_context_and_keys()
    rng = np.random.default_rng(0)
    xs = [rng.choice([-4.0, 4.0], size) for _ in range(n)]
    models = [m.encrypt(m.split_vector(x), 'c') for x in xs]
    metrics = [{'loss': m.encrypt_scalar(-4.0, 'c')} for _ in range(n)]
    out, div = agg.run_round(models, weights, [f'c{i}' for i in range(n)], metrics, None, size, m)
    w = np.array(weights) * 8.0
    np.testing.assert_allclose(m.join_chunks(m.decrypt(out), size), sum(wi * x for wi, x in zip(w, xs)), atol=1e-3)
    assert abs(m.decrypt_raw(div)[0] - w.sum()) < 1e-3


def test_round_needing_a_spare_level_the_session_lacks_is_refused():
    # The setup saw placeholder metrics; a round's real metric pushes the
    # outputs past the last-level range of the session's context.
    rule = aggregation(
        lambda r: r.clients[0].model * (1e4 / r.clients[0].metric('p')), metrics={'p': 'plain'}, value_bound=1.0
    )
    setup = compile_aggregation(rule, 1, 16, **RING)
    assert setup.range_levels == 0
    ok = compile_aggregation(rule, 1, 16, metric_values=[{'p': 1.5}], context_depth=setup.context_depth, **RING)
    assert ok.range_levels == 0
    with pytest.raises(CompilationError, match="spare CKKS level"):
        compile_aggregation(rule, 1, 16, metric_values=[{'p': 0.01}], context_depth=setup.context_depth, **RING)


def test_ckks_setup_uses_the_session_sample_counts():
    # A product by one client's sample count costs a level; placeholder counts
    # of exactly 1 used to hide it and size the context one level short.
    from cryptfed.fhe import CKKSManager

    rule = aggregation(lambda r: r.clients[0].weight * r.clients[0].model * r.clients[1].model / 1000.0)
    m = CKKSManager()
    program = CompiledAggregator(rule).prepare(2, 16, m, weights=[700.0, 300.0])
    assert program.depth == 2 and m.mult_depth >= 2


# ------------------------------------------------------------------ BFV/BGV noise
def _integer_round(rule, manager, n, size, weights, rng, metric=None):
    agg = CompiledAggregator(rule)
    agg.prepare(n, size, manager, weights=weights)
    if manager.IS_THRESHOLD:
        manager.generate_crypto_context()
        public_key, decrypt = manager._test_keys(manager.cc, agg.setup_program.uses_slot_sums)
        manager.set_joint_public_key(public_key)
        dec = lambda ct: manager._decode(decrypt(ct))
    else:
        manager.generate_crypto_context_and_keys()
        dec = manager.decrypt_raw
    xs = [rng.choice([-1.0, 1.0], size) * rule.value_bound for _ in range(n)]  # worst case
    models = [manager.encrypt(manager.split_vector(x), 'c') for x in xs]
    metrics = [{metric: manager.encrypt_scalar(rule.value_bound, 'c')} if metric else {} for _ in range(n)]
    model, div = agg.run_round(models, weights, [f'c{i}' for i in range(n)], metrics, None, size, manager)
    prog = agg.last_program
    s = 2**prog.precision_bits
    ints = {f'client{i}.model': np.round(x * s).astype(np.int64) for i, x in enumerate(xs)}
    if metric:
        ints.update({f'client{i}.metric.{metric}': int(round(rule.value_bound * s)) for i in range(n)})
    expected = prog.plan.eval_int(ints)
    got = np.round(np.concatenate([dec(c) for c in model])[:size] * s).astype(np.int64)
    assert np.array_equal(got, np.broadcast_to(np.array(expected[0], dtype=np.int64), (size,)))
    if div is not None:
        assert round(dec(div)[0] * s) == int(expected[1])
    return agg


@pytest.mark.parametrize("scheme", ["bfv", "bgv"])
def test_slot_sum_then_product_decrypts_exactly(scheme):
    # The noise model alone sized this at depth 1, where it decrypted to garbage.
    from cryptfed.fhe import BFVManager, BGVManager

    rule = aggregation(lambda r: mean(r.clients[2].model) * sum(c.weight * c.model for c in r.clients), value_bound=1.0)
    manager = BFVManager() if scheme == 'bfv' else BGVManager()
    agg = _integer_round(rule, manager, 3, 33, [588.0, 350.0, 212.0], np.random.default_rng(0))
    assert any('verified' in note for note in agg.setup_program.notes)


@pytest.mark.parametrize("scheme", ["threshold_bfv", "threshold_bgv"])
def test_threshold_noise_is_verified_with_threshold_keys(scheme):
    from cryptfed.compiler import divide_at_decryption
    from cryptfed.fhe import ThresholdBFVManager, ThresholdBGVManager

    rule = aggregation(
        lambda r: divide_at_decryption(
            sum(c['quality'] * c.model for c in r.clients), sum(c['quality'] for c in r.clients)
        ),
        metrics={'quality': 'encrypted'},
        value_bound=4.0,
    )
    manager = (ThresholdBFVManager if scheme == 'threshold_bfv' else ThresholdBGVManager)(threshold=3)
    _integer_round(rule, manager, 4, 99, [40.0, 300.0, 75.0, 1200.0], np.random.default_rng(1), metric='quality')


def test_a_round_beyond_the_verified_noise_is_refused():
    from cryptfed.fhe import BFVManager

    rule = aggregation(lambda r: sum(c.weight / r.total_weight * c.model for c in r.clients), value_bound=1.0)
    m = BFVManager()
    agg = CompiledAggregator(rule)
    agg.prepare(3, 10, m, weights=[1.0, 1.0, 2.0])
    m.generate_crypto_context_and_keys()
    agg.noise_budget = 0.5  # as if the setup had verified almost no noise
    models = [m.encrypt(m.split_vector(np.zeros(10)), 'c') for _ in range(3)]
    with pytest.raises(CompilationError, match="verified for"):
        agg.run_round(models, [1.0, 1.0, 2.0], ['a', 'b', 'c'], [{}, {}, {}], None, 10, m)


def test_polynomial_on_a_wide_domain_is_evaluated_stably():
    # exp(-t/16) on [0, 64]: the powers t^k reach 64^7 ~ 4e12, and every
    # monomial-basis evaluation (Estrin, Paterson-Stockmeyer, Horner) decrypted
    # with errors around 1, without any warning. Only a Chebyshev series is
    # accurate there.
    from cryptfed.fhe import CKKSManager

    f = lambda t: np.exp(-t / 16)
    rule = aggregation(lambda r: approx(f, r.clients[0].model, domain=(0, 64), degree=7), value_bound=64.0)
    size = 2048
    m = CKKSManager()
    agg = CompiledAggregator(rule)
    program = agg.prepare(1, size, m)
    assert 'cheb' in program.pipeline
    m.generate_crypto_context_and_keys()
    t = np.linspace(0, 64, size)
    out, _ = agg.run_round([m.encrypt(m.split_vector(t), 'c')], [1.0], ['a'], [{}], None, size, m)
    fit = np.polynomial.chebyshev.Chebyshev.interpolate(f, 7, domain=[0, 64])
    np.testing.assert_allclose(m.join_chunks(m.decrypt(out), size), fit(t), atol=1e-6)


def test_declared_domains_survive_the_rebalancing_of_sums():
    # A function of the distance to the mean of 4+ clients: rebalancing the sum
    # rebuilt the node the domain was declared on, so the rule lost its range
    # (outputs bounded by ~1e75 instead of ~1e5) and its Chebyshev evaluation.
    @aggregation
    def one_weiszfeld_step(r):
        z = sum(c.weight / r.total_weight * c.model for c in r.clients)
        num, den = 0, 0
        for c in r.clients:
            b = approx(lambda t: 1 / np.sqrt(t + 0.25), norm_sq(z - c.model), domain=(0, 16), degree=15)
            num, den = num + b * c.model, den + b
        return divide_at_decryption(num, den)

    program = compile_aggregation(one_weiszfeld_step, 6, 1000, **RING)
    assert program.output_bound < 1e7
    assert program.counts['cheb'] == 6  # evaluated as Chebyshev series
