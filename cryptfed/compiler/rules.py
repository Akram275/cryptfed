"""Standard aggregation rules written with the DSL.

These are the rules behind CrypTFed's built-in names: the server compiles
them like any custom aggregation, so they get a context sized for them
(weighted FedAvg runs at depth 1, on the smallest secure ring).
"""

from typing import Optional, Tuple

import numpy as np

from .dsl import (
    Aggregation,
    CompilationError,
    aggregation,
    approx,
    clip,
    divide_at_decryption,
    dot,
    minimum,
    norm_sq,
)
from .order import max_of, median, smallest, sort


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


# ------------------------------------------------------------------ robust rules
# Encrypted versions of published Byzantine-robust rules. They compare and
# sort encrypted values, so they run under CKKS (threshold CKKS for the deep
# ones, whose ciphertexts are refreshed by the key holders). Every comparison
# and approximation is valid on a declared range only: the arguments below
# bound the values a rule sees, and CrypTFed does not yet enforce them
# against clients that send values outside them.


def _pairwise(values, fn):
    n = len(values)
    out = {}
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = fn(values[i], values[j])
    return out


def _krum_scores(models, f, distance_bound, precision):
    n = len(models)
    d = _pairwise(models, lambda a, b: norm_sq(a - b))
    k = n - f - 2
    return [
        sum(sort([d[i, j] for j in range(n) if j != i], domain=(0, distance_bound), precision=precision)[:k])
        for i in range(n)
    ], k


def bulyan_rule(
    f: int,
    value_bound: float,
    distance_bound: float,
    tolerance: float,
    precision: Optional[float] = None,
) -> Aggregation:
    """Bulyan (El Mhamdi, Guerraoui and Rouault, ICML 2018) on encrypted updates.

    Bulyan selects theta = n - 2f models with Krum and averages, coordinate by
    coordinate, the beta = theta - 2f selected values around the median. This
    version makes two simplifications that keep the circuit shallow: the
    theta models are those with the theta lowest Krum scores (one selection,
    rather than Krum applied theta times), and the second step averages the
    beta middle values of each coordinate (a trimmed mean of the selected
    models), which equals the beta closest to the median when they are
    symmetric around it.

    Krum scores within `tolerance` of the theta-th lowest share the selection
    (see smallest()), so a near tie can admit more than theta models. The
    trimmed mean is therefore divided by (number selected) - 2f after
    decryption, which the key holders learn.

    f: number of Byzantine clients tolerated (needs n >= 4f + 3).
    value_bound: bound on every model weight. distance_bound: bound on the
    squared distance between two models. precision: error of each distance
    comparison, as a fraction of distance_bound / 2; by default small enough
    that the errors of a Krum score add up to at most tolerance / 2.
    """
    from .order import _network

    B = float(value_bound)

    @aggregation(name='bulyan', value_bound=B)
    def bulyan(r):
        n, models = r.num_clients, [c.model for c in r.clients]
        if n < 4 * f + 3:
            raise CompilationError(f"Bulyan with f={f} needs at least {4 * f + 3} clients, got {n}.")
        k = n - f - 2
        p = precision if precision is not None else max(min(1e-3, tolerance / (k * distance_bound)), 1e-6)
        scores, _ = _krum_scores(models, f, distance_bound, p)
        theta = n - 2 * f
        w = smallest(scores, theta, tolerance, domain=(0, k * distance_bound))
        kept = [wi * m for wi, m in zip(w, models)]
        # The f largest and f smallest selected values of each coordinate:
        # unselected models are moved to the low (high) end of the range, so
        # that the top (bottom) f ranks of all n values are selected ones.
        low = [x + (1 - wi) * (-B) for x, wi in zip(kept, w)]
        high = [x + (1 - wi) * B for x, wi in zip(kept, w)]
        q = 1e-3 if precision is None else precision
        top = _network(low, list(range(n - f, n)), (-B, B), q, 'bulyan')
        bottom = _network(high, list(range(f)), (-B, B), q, 'bulyan')
        trimmed = sum(kept[1:], kept[0]) - sum(top[1:], top[0]) - sum(bottom[1:], bottom[0])
        return divide_at_decryption(trimmed, sum(w[1:], w[0]) - 2 * f)

    return bulyan


#: Relative error allowed on 1/||d|| (FLAME, FoolsGold), reached with Newton steps.
INVERSE_NORM_ERROR = 1e-4


def _newton_steps(lo2: float, hi2: float, degree: int) -> int:
    """Newton steps after a degree-`degree` Chebyshev interpolant of 1/sqrt on
    [lo2, hi2] so that the relative error is below INVERSE_NORM_ERROR."""
    t = np.geomspace(lo2, hi2, 4000)
    y = np.polynomial.chebyshev.Chebyshev.interpolate(lambda x: 1 / np.sqrt(x), degree, domain=[lo2, hi2])(t)
    for steps in range(5):
        if np.max(np.abs(y * np.sqrt(t) - 1)) <= INVERSE_NORM_ERROR:
            return steps
        y = y * (3 - t * y * y) / 2
    raise CompilationError(
        f"1/||d|| cannot be approximated on norm_range ({np.sqrt(lo2):g}, {np.sqrt(hi2):g}) with degree {degree}: "
        "narrow the range or raise the degree."
    )


def _fence(y):
    """End the polynomial y (a barrier with y's declared range): products that
    follow treat y as a new variable instead of extending its polynomial, so the
    compiler still evaluates y's polynomial on its own, as a Chebyshev series
    when its power basis is unstable."""
    G = y._t.G
    lo, hi = G.domains[y.node]
    return y._wrap(G.barrier(y.node, lo, hi))


def _inverse_norms(deltas, norm_range, degree):
    """Squared norms and 1/||d||: a Chebyshev interpolant refined by Newton
    steps y <- y (3 - t y^2) / 2 (two levels each), as many as the range needs."""
    lo, hi = (float(v) for v in norm_range)
    if not 0 < lo < hi:
        raise CompilationError("norm_range must be (lo, hi) with 0 < lo < hi.")
    steps = _newton_steps(lo * lo, hi * hi, degree)
    squares = [norm_sq(d) for d in deltas]
    inverse = []
    for s in squares:
        y = approx(lambda t: 1 / np.sqrt(t), s, domain=(lo * lo, hi * hi), degree=degree)
        if steps:
            y = _fence(y)
        for _ in range(steps):
            y = y * (3 - s * (y * y)) * 0.5
        inverse.append(y)
    return squares, inverse


def flame_rule(
    value_bound: float,
    norm_range: Tuple[float, float],
    tolerance: float,
    precision: float = 1e-3,
    degree: int = 31,
) -> Aggregation:
    """FLAME (Nguyen et al., USENIX Security 2022) on encrypted updates, without
    the noise.

    FLAME admits the majority cluster of the updates (HDBSCAN on their cosine
    distances), clips the admitted updates to the median update norm S and
    adds Gaussian noise of standard deviation lambda * S. Clustering does not
    map to a circuit, so this version admits the clients whose median cosine
    distance to the others is within `tolerance` of the (n/2 + 1)-th smallest,
    i.e. the majority of mutually similar updates and any near tie with it.
    Clipping is as in FLAME. The noise, which serves differential privacy
    rather than robustness, is left out (it can be added to the decrypted
    model).

    norm_range: (lo, hi) bounds the L2 norm of every update (model minus
    global model), lo > 0. degree: of the polynomial approximating 1/||d||.
    """
    lo, hi = (float(v) for v in norm_range)

    @aggregation(name='flame', value_bound=value_bound)
    def flame(r):
        g, n = r.global_model, r.num_clients
        deltas = [c.model - g for c in r.clients]
        squares, inverse = _inverse_norms(deltas, norm_range, degree)
        cos = _pairwise(list(range(n)), lambda i, j: dot(deltas[i], deltas[j]) * inverse[i] * inverse[j])
        distance = {ij: 1 - c for ij, c in cos.items()}
        scores = [
            median([distance[i, j] for j in range(n) if j != i], domain=(0, 2), precision=precision) for i in range(n)
        ]
        admitted = smallest(scores, n // 2 + 1, tolerance, domain=(0, 2))
        norms = [s * v for s, v in zip(squares, inverse)]
        bound = median(norms, domain=(lo, hi), precision=precision)
        factors = [minimum(bound * v, 1.0, domain=(0, hi / lo), precision=precision) for v in inverse]
        num = sum(w * fct * d for w, fct, d in zip(admitted, factors, deltas))
        den = sum(admitted[1:], admitted[0])
        return divide_at_decryption(den * g + num, den)

    return flame


def foolsgold_rule(
    value_bound: float,
    norm_range: Tuple[float, float],
    similarity_floor: float,
    alpha_floor: float = 0.05,
    confidence: float = 1.0,
    precision: float = 1e-3,
    degree: int = 31,
) -> Aggregation:
    """FoolsGold (Fung, Yoon and Beschastnikh, RAID 2020) on encrypted updates,
    with a history of one round.

    FoolsGold weights each client by how dissimilar its update history is to
    the others', with pardoning and a logit, and averages the updates with
    these weights (see cryptfed.aggregators.FoolsGold). The rule language has
    no state across rounds, so the history is the current update, as
    FoolsGold(memory_size=1). Each client's largest cosine similarity must lie
    in [similarity_floor, 1] with similarity_floor > 0 (pardoning divides by
    it), and the weights are polynomial approximations, accurate to about
    1e-2.

    norm_range: (lo, hi) bounds the L2 norm of every update, lo > 0.
    alpha_floor: lower bound on the largest raw FoolsGold weight, which the
    weights are divided by (0 < alpha_floor < 1).
    confidence: the kappa of FoolsGold's logit step.
    """
    floor = float(similarity_floor)
    if not 0 < floor < 1:
        raise CompilationError("similarity_floor must be in (0, 1).")

    def logit_weight(a):
        a = np.clip(a, 1e-9, 0.99)
        return np.clip(confidence * (np.log(a / (1 - a)) + 0.5), 0.0, 1.0)

    @aggregation(name='foolsgold', value_bound=value_bound)
    def foolsgold(r):
        g, n = r.global_model, r.num_clients
        deltas = [c.model - g for c in r.clients]
        _, inverse = _inverse_norms(deltas, norm_range, degree)
        cs = _pairwise(list(range(n)), lambda i, j: dot(deltas[i], deltas[j]) * inverse[i] * inverse[j])
        top = [max_of([cs[i, j] for j in range(n) if j != i], domain=(-1, 1), precision=precision) for i in range(n)]
        recip = [approx(lambda t: 1 / t, v, domain=(floor, 1.0), degree=degree) for v in top]
        alpha = []
        for i in range(n):
            # pardoning: cs_ij * min(1, v_i / v_j)
            pardoned = [
                cs[i, j] * minimum(top[i] * recip[j], 1.0, domain=(-1 / floor, 1 / floor), precision=precision)
                for j in range(n)
                if j != i
            ]
            worst = max_of(pardoned, domain=(-1 / floor, 1 / floor), precision=precision)
            alpha.append(clip(1 - worst, 0.0, 1.0, domain=(1 - 1 / floor, 1 + 1 / floor), precision=precision))
        best = max_of(alpha, domain=(0, 1), precision=precision)
        scale = approx(lambda t: 1 / t, best, domain=(alpha_floor, 1.0), degree=degree)
        weights = [approx(logit_weight, a * scale, domain=(0, 1), degree=degree) for a in alpha]
        num = sum(w * d for w, d in zip(weights, deltas))
        den = sum(weights[1:], weights[0])
        return divide_at_decryption(den * g + num, den)

    return foolsgold
