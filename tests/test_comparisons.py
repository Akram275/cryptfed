"""Comparisons in the rule language: absolute, sign, minimum, maximum and clip,
lowered to polynomial circuits by cryptfed.compiler.compare."""

import numpy as np
import pytest

from cryptfed.compiler import (
    CompilationError,
    absolute,
    aggregation,
    clip,
    compile_aggregation,
    maximum,
    minimum,
    sign,
    sum_slots,
)
from cryptfed.compiler import compare
from cryptfed.compiler.integer import intervals
from cryptfed.compiler.passes import base_domains
from cryptfed.fhe.ckks_manager import CKKSManager

RING = dict(ring_for_depth=lambda d: 65536 if d <= 17 else 131072)


def _clients(n, P, scale, seed=0):
    rng = np.random.default_rng(seed)
    b = {'global_model': rng.uniform(-scale, scale, P) * 0.5}
    for i in range(n):
        b[f'client{i}.model'] = rng.uniform(-scale, scale, P)
    # exact ties and zeros: the hardest points for a polynomial comparison
    b['client0.model'][:4] = 0.0
    b['client1.model'][4:8] = b['client0.model'][4:8]
    return b


def _rules(M):
    @aggregation(value_bound=M)
    def l1(r):
        return sum(absolute(c.model, domain=(-M, M)) for c in r.clients)

    @aggregation(value_bound=M)
    def largest(r):
        return maximum(r.clients[0].model, r.clients[1].model, domain=(-M, M))

    @aggregation(value_bound=M)
    def smallest(r):
        return minimum(r.clients[0].model, r.clients[1].model, domain=(-M, M))

    @aggregation(value_bound=M)
    def clipped_mean(r):
        g = r.global_model
        s = sum(clip(c.model - g, -M / 4, M / 4, domain=(-2 * M, 2 * M)) for c in r.clients)
        return g + s * (1.0 / len(r.clients))

    return {
        'l1': (l1, lambda b, n: sum(np.abs(b[f'client{i}.model']) for i in range(n)), M),
        'max': (largest, lambda b, n: np.maximum(b['client0.model'], b['client1.model']), 2 * M),
        'min': (smallest, lambda b, n: np.minimum(b['client0.model'], b['client1.model']), 2 * M),
        'clip': (
            clipped_mean,
            lambda b, n: b['global_model']
            + sum(np.clip(b[f'client{i}.model'] - b['global_model'], -M / 4, M / 4) for i in range(n)) / n,
            2.25 * M,
        ),
    }


# ------------------------------------------------------------------ semantics
@pytest.mark.parametrize("M", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("name", ['l1', 'max', 'min', 'clip'])
def test_compiled_comparisons_are_within_the_declared_precision(M, name):
    rule, exact, width = _rules(M)[name]
    n, P = 3, 2000
    b = _clients(n, P, M)
    prog = compile_aggregation(rule, n, P, **RING)
    out, _ = prog.run_plain(b)
    # default precision 1e-3 of each |.|'s domain; maximum/minimum/clip halve it,
    # l1 and clip add n of them
    terms = n if name in ('l1', 'clip') else 1
    assert np.max(np.abs(out - exact(b, n))) <= 1e-3 * width * terms
    assert 'cmp[' in prog.pipeline


@pytest.mark.parametrize("method", compare.METHODS)
def test_both_lowerings_compute_the_same_function(method):
    rule, exact, width = _rules(1.0)['max']
    tracer, roots = rule.trace(2, 500)
    G = tracer.G
    b = _clients(2, 500, 1.0, seed=3)
    ranges = intervals(G, roots, rule.value_bound, 500, base_domains(G, roots))
    lowered, notes = compare.lower(G, roots, method, ranges)
    assert not compare.has_comparisons(G, lowered)
    assert notes and ('Chebyshev' in notes[0]) == (method == 'cheb')
    exact_out = G.eval_plain(roots, b)[0]
    np.testing.assert_allclose(exact_out, exact(b, 2))
    assert np.max(np.abs(G.eval_plain(lowered, b)[0] - exact_out)) <= 1e-3 * width


def test_sign_is_exact_away_from_zero_and_zero_at_zero():
    @aggregation(value_bound=1.0)
    def signs(r):
        return sign(r.clients[0].model, domain=(-1, 1), precision=1e-2)

    x = np.concatenate([np.linspace(-1, -0.01, 300), [0.0], np.linspace(0.01, 1, 300)])
    prog = compile_aggregation(signs, 1, x.size, **RING)
    out, _ = prog.run_plain({'client0.model': x, 'global_model': x})
    np.testing.assert_allclose(out, np.sign(x), atol=compare.SIGN_TOLERANCE)
    assert out[300] == 0.0


def test_finer_precision_costs_depth():
    def at(p):
        @aggregation(value_bound=1.0)
        def a(r):
            return absolute(r.clients[0].model, precision=p)

        return compile_aggregation(a, 1, 100, **RING).depth

    assert at(1e-2) < at(1e-3) < at(1e-4)


def test_domain_defaults_to_the_value_bound_range():
    @aggregation(value_bound=2.0)
    def implicit(r):
        return absolute(r.clients[0].model - r.clients[1].model)

    @aggregation(value_bound=2.0)
    def explicit(r):
        return absolute(r.clients[0].model - r.clients[1].model, domain=(-4, 4))

    a = compile_aggregation(implicit, 2, 10, **RING)
    b = compile_aggregation(explicit, 2, 10, **RING)
    assert a.depth == b.depth and a.pipeline == b.pipeline
    assert any('[-4, 4]' in note for note in a.notes)


def test_python_and_numpy_spellings():
    @aggregation(value_bound=1.0)
    def spelled(r):
        a, b = r.clients[0].model, r.clients[1].model
        return abs(a) + np.abs(b) + np.maximum(a, b) + np.minimum(a, 0.5) + np.sign(a)

    b = _clients(2, 300, 1.0)
    out, _ = compile_aggregation(spelled, 2, 300, **RING).run_plain(b)
    a, c = b['client0.model'], b['client1.model']
    ref = np.abs(a) + np.abs(c) + np.maximum(a, c) + np.minimum(a, 0.5) + np.sign(a)
    mask = np.abs(a) > 0.02  # sign is only exact away from 0
    assert np.max(np.abs(out - ref)[mask]) < 0.02


def test_absolute_keeps_zero_padding_for_slot_sums():
    @aggregation(value_bound=1.0)
    def l1_trust(r):
        return sum(sum_slots(absolute(c.model - r.global_model, domain=(-2, 2))) * 0.01 * c.model for c in r.clients)

    b = _clients(2, 100, 1.0)
    prog = compile_aggregation(l1_trust, 2, 100, **RING)
    out, _ = prog.run_plain(b)
    ref = sum(0.01 * np.abs(b[f'client{i}.model'] - b['global_model']).sum() * b[f'client{i}.model'] for i in range(2))
    np.testing.assert_allclose(out, ref, atol=0.05 * np.abs(ref).max())


# ------------------------------------------------------------------ refusals
@pytest.mark.parametrize("scheme", ['bfv', 'bgv'])
def test_integer_schemes_refuse_comparisons(scheme):
    rule = _rules(1.0)['max'][0]
    with pytest.raises(CompilationError, match="need CKKS"):
        compile_aggregation(rule, 2, 10, scheme=scheme)


def test_unbounded_comparison_and_too_fine_precision_are_refused():
    @aggregation(value_bound=1.0)
    def fine(r):
        return absolute(r.clients[0].model, precision=1e-9)

    with pytest.raises(CompilationError, match="finer than the finest"):
        compile_aggregation(fine, 1, 10, **RING)


def test_comparison_of_plaintext_constants_is_folded():
    @aggregation(value_bound=1.0)
    def const(r):
        return maximum(r.clients[0].model, 0.25) * 0 + r.clients[0].model * float(abs(-2.0))

    prog = compile_aggregation(const, 1, 10, **RING)
    assert 'cmp[' not in prog.pipeline


# ------------------------------------------------------------------ encrypted
@pytest.mark.slow
def test_encrypted_clip_matches_the_plain_circuit():
    rule, exact, width = _rules(1.0)['clip']
    n, P = 3, 1000
    b = _clients(n, P, 1.0, seed=5)
    probe = CKKSManager()
    probe.configure_ckks(1, ring_dim=None)
    prog = compile_aggregation(rule, n, P, ring_for_depth=probe.ring_dim_for_depth)
    plain, _ = prog.run_plain(b)
    m = CKKSManager()
    m.configure_ckks(prog.depth, ring_dim=None)
    m.generate_crypto_context_and_keys()
    enc = {k: m.encrypt(m.split_vector(v), 'x') for k, v in b.items()}
    model, _, _ = prog.run_encrypted(m.cc, m.slot_count, enc)
    out = m.join_chunks(m.decrypt(model), P)
    np.testing.assert_allclose(out, plain, atol=1e-5)
    assert np.max(np.abs(out - exact(b, n))) <= 1e-3 * width * n


def test_composite_errors_are_measured_not_trusted():
    from cryptfed.compiler import compare

    x = compare._grid()
    for options, check in ((compare.abs_options(), 'abs'), (compare.sign_options(), 'sign')):
        for _depth, bound, steps, name in options:
            s = x
            for c in steps:
                s = np.polynomial.polynomial.polyval(s, c)
            if check == 'abs':
                assert np.max(np.abs(x * s - np.abs(x))) <= bound, name
            else:
                far = np.abs(x) > bound
                assert np.max(np.abs(s[far] - np.sign(x[far]))) <= compare.SIGN_TOLERANCE, name
                assert np.max(np.abs(s)) <= 1 + compare.SIGN_TOLERANCE, name


def test_minimax_composites_are_shallower():
    from cryptfed.compiler import compare

    steps, err, depth, name = compare.choose_abs('composite', 1e-3)
    assert depth == 12 and err <= 1e-3 and 'minimax' in name  # g3/f3: depth 16
    steps, gap, depth, name = compare.choose_sign(1e-2)
    assert depth == 13 and gap <= 1e-2 and 'minimax' in name  # g3/f3: depth 15


def test_composites_hold_slightly_beyond_their_domain():
    # A minimax composite is exact on its design interval only: the margin
    # keeps every chosen circuit correct up to 1.05 M, as g3/f3 is (1.06 M).
    from cryptfed.compiler import compare

    x = np.linspace(-1.05, 1.05, 200001)
    for p in (1e-2, 1e-3, 1e-4):
        steps, err, depth, name = compare.choose_abs('composite', p)
        s = x
        for c in steps:
            s = np.polynomial.polynomial.polyval(s, c)
        assert np.max(np.abs(x * s - np.abs(x))) <= 1.1 * err, name
    for gap in (1e-1, 1e-2, 1e-3):
        steps, g, depth, name = compare.choose_sign(gap)
        s = x
        for c in steps:
            s = np.polynomial.polynomial.polyval(s, c)
        far = np.abs(x) >= g
        # (bounds are measured on a grid: 1% for the maxima between its points)
        assert np.max(np.abs(s[far] - np.sign(x[far]))) <= 1.01 * compare.SIGN_TOLERANCE, name
