# The aggregation compiler

`cryptfed.compiler` turns an aggregation rule written as a Python function into
an FHE circuit, optimises it, and sizes the encryption context for it. This
page describes what a rule can use and how each construct is compiled. The
README gives a short introduction, and
[`examples/write_a_rule.py`](../examples/write_a_rule.py) walks through
several rules and the compiler's report.

## Writing a rule

Write the rule as a Python function of the round. Encrypted values (client
models, the global model, metrics declared `'encrypted'`) support `+`, `-`, `*`,
division by plaintext numbers, `sum_slots`/`dot`/`norm_sq`/`mean`, polynomials
(`poly`) and polynomial approximations of any function on a declared range
(`approx`). `divide_at_decryption` divides the result by an encrypted scalar
after decryption. `absolute`, `sign`, `minimum`, `maximum` and `clip` (also
spelled `abs(x)`, `np.maximum(a, b)`, ...) compare encrypted values through
polynomial circuits (CKKS only, see below). Branches on encrypted values, `<`
and division by an encrypted value raise a `CompilationError` that says what to
use instead.

```python
import numpy as np
from cryptfed.compiler import aggregation, approx, norm_sq, compile_aggregation

@aggregation
def trust_fedavg(r, eta=0.5):
    g = r.global_model
    terms = []
    for c in r.clients:                       # unrolled for the round's clients
        delta = c.model - g
        trust = approx(lambda t: np.exp(-4 * t), 0.5 * norm_sq(delta), domain=(0, 1))
        terms.append(c.weight / r.total_weight * trust * delta)
    return g + eta * sum(terms)

print(compile_aggregation(trust_fedavg, num_clients=8, model_size=65536).explain())
# depth 5 (as written: 12), ring dimension 16384, chosen pipeline poly[estrin]+fold+balance

orchestrator = CrypTFed(model_fn=create_model, clients=clients, test_data=(x_test, y_test),
                        fhe_scheme="ckks", custom_aggregation=trust_fedavg)
```

## How the circuit is optimised

The compiler merges plaintext constants where they cost no depth, rewrites
polynomials with depth-optimal evaluators (Estrin, Paterson-Stockmeyer, or
OpenFHE's Chebyshev series for high degrees), rebalances products, and keeps the
candidate with the lowest predicted cost for the ring dimension its depth needs.
Power-basis polynomials are evaluated on their variable centred on its declared
domain (x - c), which keeps their rounding small at no level, and products by a
small integer (2 x, 3 x y) become additions, which cost no level either.
It then evaluates with lazy relinearisation and one rotation-and-sum per vector.
On the rule above (8 clients, 65,536 parameters) this took the circuit from
depth 12 to 5 and the aggregation from about 31 s to 3.2 s.

### How far from optimal

`explain()` prints a lower bound on the depth of any circuit computing the rule
(`depth bound`), with the rule's degree in the encrypted inputs, and says when
the compiled circuit meets it. A ciphertext product at most doubles the degree,
so a rule of degree D needs depth ceil(log2 D), and ceil(log2(D + 1)) when a
top-degree term has a non-integer coefficient, which CKKS can only make with a
product by a plaintext constant (one level). The degree is the formal degree of
the graph, and comparisons and `approx` count as their polynomials, so the bound
holds for the chosen approximation. FedAvg, FedNova and the fairness-weighted
rules meet it, and `trust_fedavg` is one level above
(`prog.depth_optimal`, `prog.depth_bound`).

## Schemes and client metrics

Custom aggregations run with every scheme (`ckks`, `bfv`, `bgv` and their
`threshold_` variants), or in NumPy with `use_fhe=False`. Polynomial
approximations are only valid inside their declared range: a robust rule needs
a bound the clients cannot exceed. Client metrics are sent through payload mode
(`use_payload_mode=True`, `custom_metrics_fn`,
`add_payload_item_config(name, ..., encrypt=True)`).

## Comparisons

Comparisons are approximations valid on a domain, declared per call
(`clip(delta, -tau, tau, domain=(-1, 1))`) or derived from `value_bound`. The
compiler picks between two circuits for `|x|`: a composite sign polynomial and
a single Chebyshev interpolant, and reports the error and depth in `explain()`.
The composite is the shallowest that meets the precision among minimax
composites of odd polynomials of degree 7 and 15 (Lee, Lee, Kim and No, IEEE
TDSC 2021; `cryptfed/compiler/sign_tables.py`, designed by
`tools/design_sign_polynomials.py`) and the g3/f3 composites of Cheon, Kim and
Kim (ASIACRYPT 2020). At the default precision (an error of 1e-3 of the domain)
one `|x|` costs 12 levels (16 with g3/f3) and the ring dimension 32,768 to
65,536, so a clipping or coordinate-wise `minimum` rule fits in a single-key
context. Every composite is designed on 1.05 times the declared domain, so
it stays correct for values up to 5% beyond it, and a sign used to select
(`select`, Krum) is accurate to 2^-20 outside its gap. A value further
outside the domain gives a wrong result, so the domain must be a bound the
clients cannot exceed. Comparisons need CKKS:
BFV/BGV refuse them.

## Order statistics

Order statistics over clients are compare-exchange networks of these
comparisons, the shallowest once pruned to the ranks needed of Batcher's
odd-even merge sort, the fastest sorting network known for up to 20 values
(Dobbelaere's list) and, for a minimum or maximum, a tournament tree. The median
of 10 values takes 7 comparisons in a row (Batcher: 10):
`sort(xs)`, `order_stat(xs, k)`, `median(xs)`, `trimmed_mean(xs, trim)`,
`max_of(xs)` and `min_of(xs)`, entry-wise on model vectors (the
coordinate-wise median and trimmed mean of Yin et al., 2018) or on per-client
scalars. A chain written as a loop, `m = maximum(m, c.model)`, is rebuilt as a
balanced tree. Two values closer than a comparison's resolution come out as a
blend of the two, which for a median or a trimmed mean costs at most their gap.

```python
from cryptfed.compiler import aggregation, median

@aggregation(value_bound=0.1)
def coordinate_median(r):
    return median([c.model for c in r.clients], domain=(-0.1, 0.1))
```

## Selection by score (Krum, Multi-Krum)

Clients are selected by score with `argmin(scores, tolerance, domain)` and
`smallest(scores, k, tolerance, domain)`, which return selection weights, and
`select(weights, models)`, the weighted mean of the selected models (divided
after decryption). Scores within a quarter of the tolerance of the minimum (or
of the k-th smallest) get weight 1, so near-tied scores share the selection
instead of one being picked at random. Krum and Multi-Krum then read like
their definition:

```python
from cryptfed.compiler import aggregation, argmin, norm_sq, select, sort

@aggregation(value_bound=0.1)
def krum(r, f=3):
    n = r.num_clients
    d = {(i, j): norm_sq(a.model - b.model) for i, a in enumerate(r.clients)
         for j, b in enumerate(r.clients) if i < j}
    dist = lambda i, j: d[min(i, j), max(i, j)]
    scores = [sum(sort([dist(i, j) for j in range(n) if j != i], domain=(0, 2))[:n - f - 2])
              for i in range(n)]
    return select(argmin(scores, tolerance=0.05, domain=(0, 2 * (n - f - 2))),
                  [c.model for c in r.clients])
```

Sorting networks on scalars (one value per client) are batched: the n score
networks of Krum, which have the same shape and do not depend on each other,
run as one network on ciphertexts that hold one client's values per slot. For
10 clients this takes the compiled Krum from 6,989 ciphertext products to
1,139 (predicted 459 s to 116 s per aggregation for LeNet-5).

## Interactive refresh (threshold CKKS)

Deeper rules (a chain of comparisons, such as the maximum of many clients or a
median) run under threshold CKKS, where the key holders can refresh a
ciphertext in one interactive round (OpenFHE's multiparty bootstrapping, about
0.1 s per ciphertext for each party). The compiler places the refreshes and
costs them against the ring dimension a deeper context would need: the median
of 3 clients (depth 48 as written) runs at context depth 8 on ring 32,768, with
128 refreshes of 4-chunk models in 19 rounds. `explain()` reports the number of
refreshes and rounds. Each refresh is a masked decryption by all the key
holders and adds an error of about 2e-6. Single-key CKKS refuses rules deeper
than its context.

## BFV and BGV

Under BFV and BGV the same rule is evaluated exactly in fixed point. Inputs are
rounded to multiples of 2^-16 (or coarser, see below), sample-count weights stay
exact fractions, and the decryption parties divide out the scale. These schemes
cannot rescale, so every product of encrypted values multiplies the fixed-point
scales. The compiler sizes the plaintext modulus from a bound on the inputs
(`@aggregation(value_bound=8.0)`, enforced at encryption), lowers the input
precision to as coarse as 2^-8 when that is what fits, and rejects rules that
need more (such as the trust rule above) with a pointer to CKKS. Weighted
averages, metric-weighted averages and rules with one distance fit;
`compile_aggregation(rule, n, size, scheme="bfv").explain()` shows the result.
How much noise BFV/BGV tolerate depends on the moduli OpenFHE picks, so before
the session the server runs the compiled rule once on worst-case inputs in a
throwaway context with the session's parameters (and threshold keys under
`threshold_bfv`/`threshold_bgv`), and keeps the smallest depth at which it
decrypts exactly with noise to spare.

## CKKS value limits

Under CKKS, `value_bound` decides whether the context needs a spare level. At
its last level, CKKS holds values below about 2^16, but anything that involves
a plaintext constant added earlier is far more fragile: a product (by a
constant or by another ciphertext) or an addition across levels there goes
wrong once its result, or the added constant scaled by what multiplies it,
exceeds about 2^9. Beyond these limits CKKS decrypts to garbage without an
error. The compiler bounds every value from `value_bound` and the declared
ranges, adds a level when a program can cross a limit, and `explain()` reports
it. During a session, a round whose weights or plaintext metrics need a level
the context (sized at setup) lacks is refused with a `CompilationError`
instead of returning a wrong model.

## Standard rules

`cryptfed.compiler.rules` holds rules the library itself uses. `fedavg` (and
`fedavg_rule(value_bound, precision_bits)` for other bounds) is the weighted
average behind the built-in names `fedavg`, `ckks_fedavg`, `integer_fedavg`
and `fedavgm`, so the default aggregator gets a context sized for it like any
custom rule.

The module also builds three Byzantine-robust rules for encrypted updates.
Each is a function returning an `@aggregation` rule, to pass as
`custom_aggregation=` (they need threshold CKKS for their refreshes):

- `bulyan_rule(f, value_bound, distance_bound, tolerance)`: Bulyan (El Mhamdi
  et al., 2018). It selects the n - 2f models with the lowest Krum scores and
  averages each coordinate's selected values without the f largest and f
  smallest. Scores within `tolerance` of the cut share the selection, and the
  result is divided by the number selected minus 2f after decryption, which
  the key holders learn. It needs n >= 4f + 3.
- `flame_rule(value_bound, norm_range, tolerance)`: FLAME (Nguyen et al.,
  2022) without its noise. It admits the clients whose median cosine distance
  to the others is within `tolerance` of the majority's, and clips the
  admitted updates to the median norm.
- `foolsgold_rule(value_bound, norm_range, similarity_floor)`: FoolsGold
  (Fung et al., 2020) with a history of one round, the same as
  `FoolsGold(memory_size=1)`.

FLAME and FoolsGold need `1/||d||`, a Chebyshev interpolant on `norm_range`
refined by as many Newton steps as needed for a relative error below 1e-4.
`norm_range` therefore bounds every update's norm, as a declared domain does.

`approx` keeps its polynomial as a Chebyshev series when high degree on a wide
or off-centre domain makes its power-basis coefficients unreliable (for
example degree 31 on [0.01, 9]). The other optimisations then leave it as one
step.

## Declared bounds are not enforced yet

Every polynomial approximation, and so every comparison, is only correct on
its declared domain, and a malicious client chooses its own inputs. CrypTFed
does not yet check that encrypted inputs respect the declared bounds (BFV/BGV
only bound the magnitude at encryption, on the client). A rule is therefore
robust only against clients whose inputs stay within its domains.
