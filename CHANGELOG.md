# Changelog

All notable changes to CrypTFed will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-16

First release on PyPI (`pip install cryptfed`).

### Added
- PyTorch models: `model_fn` may return a `torch.nn.Module` (trained with cross-entropy and Adam) or a `cryptfed.TorchModel` (choice of loss, optimizer and device), besides a compiled Keras model. `cryptfed.models` puts both behind one interface (`as_model`, `ModelAdapter`, `KerasModel`, `TorchModel`): weights as NumPy arrays, local training with FedProx's proximal step and the gradient-ascent attack, evaluation and seeding. A module's aggregated weights are the floating-point entries of its `state_dict`; integer buffers stay local. `run()` and custom metrics receive the object `model_fn` returned. New example `examples/pytorch_cifar10.py`.
- Continuous integration (`.github/workflows/tests.yml`): ruff, black and mypy, then the tests with TensorFlow on Python 3.10 and 3.12 and with PyTorch alone (Keras 3 on the PyTorch backend, without TensorFlow) on Python 3.12. Pushes and pull requests skip the tests marked `slow`, the weekly and manual runs run all of them.
- Parallel local training: `CrypTFed(client_workers=k)` trains the sampled clients in k worker processes (`core/client_pool.py`), each pinned to its clients so that their models and optimizer states persist as in a sequential session. Encryption, attacks on updates and metrics stay in the main process, and workers receive no key material. `FederatedClient.train_locally` and `training_replica` split local training out of `execute_training_round`. Examples take `--client-workers`.
- `CrypTFed(seed=...)` seeds client sampling.
- Byzantine-robust rules for encrypted updates in `cryptfed.compiler.rules`: `bulyan_rule` (Bulyan with selection by Krum score and a tie-exact trimmed mean), `flame_rule` (FLAME's majority admission and norm clipping, without the noise) and `foolsgold_rule` (FoolsGold with a one-round history). Their inverse norms are Chebyshev interpolants refined by Newton steps.
- Experimental GPU aggregation: `CrypTFed(fhe_device="gpu")` (or `"gpu:<index>"`) evaluates compiled CKKS aggregations, single-key or threshold, with FIDESlib. A separate worker process (`cryptfed/gpu/worker.cu`, built with `cryptfed/gpu/build.sh`) reads the context and keys the pip OpenFHE build serialised, keeps every intermediate value on the GPU, and exchanges only the inputs, the outputs and the ciphertexts that go to the key holders for a refresh. `cryptfed.compiler.gpu.GPUBackend` drives it, `CompiledAggregator.set_device` selects it, and examples take `--fhe-device`. Any other aggregator or scheme raises an error rather than running on the CPU unnoticed. See `docs/gpu.md`.
- Comparisons in custom aggregation rules (CKKS): `absolute`, `sign`, `minimum`, `maximum` and `clip` in `cryptfed.compiler`, also reached through `abs(x)`, `np.abs`, `np.sign`, `np.maximum` and `np.minimum`. Each is lowered to a polynomial circuit valid on a declared domain (or one derived from `value_bound`), with a chosen precision: composite sign polynomials (Cheon, Kim, Kim) or a Chebyshev interpolant of `|x|`, both costed as candidates. `explain()` reports the circuit, its error and depth.
- Interactive refresh under threshold CKKS (OpenFHE `IntMPBoot*`): `ThresholdChannel.refresh` re-encrypts ciphertexts in one round with the key holders (any t of them with a t-of-n threshold). The compiler places refreshes in rules deeper than a context (`passes.place_refresh`), costs every context depth against the ring it needs, and the runtime batches independent refreshes into one round. Rules such as the coordinate-wise median of 3 clients now run; single-key CKKS refuses rules deeper than its context, with a hint.
- Order statistics in custom rules: `sort`, `order_stat`, `median`, `trimmed_mean`, `max_of` and `min_of`, as compare-exchange networks (pruned to the ranks needed). Chains of `maximum`/`minimum` written as loops are rebuilt as balanced trees.
- t-of-n threshold decryption: `decryption_threshold=t` (default: every key holder), so any t key holders decrypt and refresh and any t - 1 learn nothing. With t = n the protocol is unchanged. Two sharings (`threshold_sharing`): `'shamir'` (default), the construction of Mouchet, Bertrand and Hubaux, where the key holders re-share their n-of-n key shares with Shamir t-of-n sharings and any t of them decrypt with t partial shares, scaled by Lagrange coefficients (`core/shamir.py`, which reads and writes OpenFHE keys through their JSON serialisation); and `'replicated'`, which runs OpenFHE's n-of-n protocol over C(n, t-1) replicated key shares with OpenFHE's public API only (`core/threshold_channel.py`). Clients have an `online` flag to simulate dropouts; too few online key holders raise `KeyHoldersUnavailable`. The noise checks of threshold BFV/BGV and the compiler's refresh costs account for the number of key-generation and partial shares.
- Selection by score: `argmin`, `smallest` (selection weights with an explicit tolerance for near ties) and `select` (weighted mean of the selected models, divided after decryption), enough to write Krum and Multi-Krum. Networks on scalars are batched: independent networks of the same shape run as one network on packed ciphertexts (`pack`/`extract` IR nodes, one value per slot), and sums of their outputs are extracted once.
- Benchmark tables and exports: `BenchmarkManager.summarize()` (statistics per metric, or per metric and client), `per_round()` (one row per round), `export_summary_csv`, `export_rounds_csv`, `export_all` (event log plus both tables, also written by `evaluate_and_export`) and `clear()`.
- `cryptfed.compiler.rules`: weighted FedAvg as a standard compiled rule (`fedavg`, `fedavg_rule(value_bound, precision_bits)`), and the aggregator name `fedavg`.
- `server.aggregate_and_update` accepts compiled aggregators.
- Documentation pages `docs/aggregation_compiler.md` (writing rules, optimisation passes, comparisons, order statistics, refresh, BFV/BGV limits) and `docs/threshold.md` (t-of-n sharings, costs, assumptions). The README is shorter and points to them, and it gains a Byzantine-robust encrypted example and a Limitations section.
- `explain()` reports a lower bound on the depth of any circuit computing the rule (degree argument, `cryptfed/compiler/certificate.py`) and whether the compiled circuit meets it; `CompiledAggregation` gains `degree`, `depth_bound`, `total_depth` and `depth_optimal`.
- Minimax composite sign polynomials (`cryptfed/compiler/sign_tables.py`, designed by `tools/design_sign_polynomials.py`): comparisons use the shallowest of these and the Cheon-Kim-Kim composites, 2 to 7 levels fewer per comparison at equal precision (|x| to 1e-3 of its domain: depth 12 instead of 16). Composites are designed on 1.05 times the declared domain and hold up to it, and signs used for selection are accurate to 2^-20.
- The fastest sorting networks known for 5 to 20 values and tournament trees: order statistics use the shallowest pruned network (median of 10 values: 7 comparisons deep instead of 10).
- Products by small integers (2 <= |k| <= 64) are computed with additions, which cost no CKKS level.

### Removed
- `SecureCkksFedAvg` and `SecureIntegerFedAvg`: the names `ckks_fedavg`, `integer_fedavg` and `auto` (under FHE) now run the compiled FedAvg.

### Fixed
- Polynomials re-synthesised in the power basis are evaluated on their variable centred on its declared domain, and the stability check uses that centred range and the interpolation error of `approx`: `trust_fedavg` compiles to depth 5 again (Estrin) instead of 7 (Chebyshev), with a worst-case encrypted error of 2e-7.
- `approx` at high degree on a wide or off-centre domain (degree 31 on [0.01, 9]) passed the compiler power-basis coefficients that rounding had already ruined, so the circuit computed another function. It now keeps the Chebyshev series in that case.
- Client sampling drew the same clients in every round after the first: clients with `deterministic_seed` reseed Python's global random state while training. The orchestrator now samples from its own generator (new `seed` argument), and the random-noise and label-shuffling attacks use a per-client generator.
- Registered custom metrics were never computed, and evaluating them reset the profile table: the orchestrator now evaluates `round_end` and `experiment_end` metrics.
- Benchmark exports and plots create missing folders, return the path written, and plots return the figure when no `save_path` is given (they were closed unseen). Plots no longer change the global matplotlib style, the radar summary no longer has an empty frame, and the deprecated `boxplot(labels=)` is gone.
- `log_event` drops non-numeric values with a warning instead of raising inside the training loop, and a tag can no longer overwrite a core column.
- `Final Accuracy` is logged in percent, like `Model Accuracy`.
- The CPU runtime of compiled rules kept every intermediate ciphertext until the end of the run, so large comparison rules (FoolsGold at ring 2^16) ran out of memory. It now frees each value after its last use, as the GPU backend does.

### Changed
- TensorFlow is no longer a required dependency: install the `tensorflow` extra for Keras on TensorFlow or the `torch` extra for PyTorch (`pip install cryptfed[torch]`). `verify_installation.py` accepts either.
- Compiled aggregations reuse a round's program when the clients, their weights and the plaintext metrics repeat (`CompiledAggregator.PROGRAM_CACHE_SIZE` programs are kept), so a session with full participation compiles once instead of every round.
- The code is formatted with black (120 columns) and passes ruff and mypy; `ruff` replaces `flake8` in the dev extras.
- The built-in FedAvg (`auto`, `fedavg`, `ckks_fedavg`, `integer_fedavg`) and FedAvgM are compiled rules: the context is sized for them (CKKS: depth 1 on the smallest secure ring instead of depth 2 on ring 32768), FedAvgM now works under BFV and BGV, and BFV/BGV accept model weights up to `value_bound` (8 by default, an aggregator argument) instead of 64.
- Benchmark profiles match metrics by name and by a few name endings (`profiles_of`) instead of by any shared word, and filtered exports use the same rule. `CSV` timestamps are ISO 8601 and the column order is fixed. matplotlib and seaborn are imported only when a plot is drawn.
- Threshold key holders keep their additive shares in `FederatedClient.key_shares` (`secret_key_share` remains for a key holder with a single share), or a Shamir share of the key after resharing (`shamir_point`), and `ThresholdChannel` raises `KeyHoldersUnavailable` (a `RuntimeError`) instead of `ValueError` when too few key holders take part.
- Comparisons normalise wide or narrow domains by one product before the first polynomial step (every step then stays in the stable power basis on [-1, 1], instead of being forced into Chebyshev series), and refreshes go on the input of a polynomial step rather than on the several powers the step computes.
- Compile time of large graphs (thousands of nodes, e.g. order statistics): scalar fusion ranks alternatives with memoised counts instead of a traversal per alternative (quadratic), duplicate candidate graphs are skipped, and refresh placements are ranked at one context depth before the best two are tried at every depth. The median of 10 clients compiles in about 20 s instead of more than 10 minutes.

## [0.2.0] - 2026-12-11

This release breaks compatibility: the FHE graph API is replaced by `cryptfed.compiler` (see Removed).

### Security
- Single-key mode: the key pair is generated by a client and shared among clients only; the server holds a public view and cannot decrypt (it previously shared the manager object holding the secret key).
- Threshold mode: dealer-free OpenFHE multiparty key generation through `ThresholdChannel` (key holders used to hand their secret keys to the server), joint relinearization and EvalSum keys, and lead/main partial decryption by all key holders. Incomplete share sets are refused.
- Aggregators that need plaintext no longer decrypt every client update silently under FHE: this requires `allow_individual_decryption=True`.
- Unknown aggregator names raise instead of silently disabling FHE.
- SecureKrum decrypts only pairwise distances, through the clients, and never falls back to a random choice.

### Fixed
- `run()` returned the model from before the last aggregation.
- BFV/BGV FedAvg overflowed the plaintext modulus for realistic sample counts; weights are now bounded and out-of-range values are rejected.
- One chunk layout for clients, server and decryption (re-encrypted multi-chunk models were reconstructed wrongly); CKKS uses all N/2 slots.
- FoolsGold and FLAME follow their papers; FoolsGold previously gave a sign-flipping attacker 10x the weight of honest clients.
- FedProx has its proximal term (`proximal_mu` on clients); FedProx and FedAvgM apply server momentum to updates, across rounds.
- Krum/Multi-Krum: `f=0` can be chosen, `n >= 2f + 3` is enforced; SecureKrum scores whole updates with the Krum rule.
- FHE runs without test data crashed on a forbidden state transition.
- Bandwidth is measured as the serialized ciphertext size.
- Packaging: wheels now include all subpackages; `openfhe` is declared; OpenFHE pinned to 1.5.x (the version the CKKS limits were measured on); Python >= 3.10, Linux x86_64 only (the platforms `openfhe-numpy` publishes wheels for: CPython 3.10 and 3.12).
- Custom aggregations (found by differential fuzzing against a NumPy reference and by whole sessions under every scheme):
  - BFV/BGV results could decrypt to garbage: the noise model mispredicted OpenFHE's noise budget (e.g. a slot sum followed by a product, and every threshold session). The setup now verifies the depth by running the rule on worst-case inputs in a throwaway context with the session's parameters and kind of keys, and a round may not exceed the verified noise.
  - CKKS results could decrypt to garbage at the last level of the context: values above about 2^16, and, much earlier, products and cross-level additions involving a plaintext constant added upstream (off by exactly 2^10 once the result or the scaled constant passes about 2^9; this affected Estrin evaluations of polynomials with large coefficients and rules such as `weight * (4 - loss) * model`). The compiler tracks added constants and exact polynomial ranges, and such programs get a spare level.
  - A CKKS round whose weights or plaintext metrics needed a spare level the session's context lacked ran anyway with only a log warning; it is now refused with a `CompilationError`, as BFV/BGV rounds that do not fit already were.
  - The CKKS setup ignored the session's sample counts (a rule scaling by one client's count was sized a level short); BFV/BGV setups now also size for the smallest client of a round.
  - BFV/BGV weights over many clients were rounded by up to 10%; sample-count weights stay exact fractions (denominators up to 2^32) and other constants keep their significant bits. Rounding above 0.1% is reported.
  - Rules over about 1000 clients raised `RecursionError`; deep BFV/BGV rules raised `OverflowError` instead of being rejected.
  - Output bounds use the ranges declared with `poly`/`approx` (the trust rule's bound fell from 6e22 to 16).
  - numpy functions, non-finite constants and degenerate rules give clear `CompilationError`s; `approx` accepts scalar functions.
  - Polynomials on wide domains (e.g. degree 15 on [0, 16], or degree 7 on [0, 64]) decrypted to wrong values or failed: every monomial-basis evaluation loses precision as max|x|^degree grows. Above 2^20 they are now evaluated as Chebyshev series.
  - Ranges declared with `approx`/`poly` on a function of a sum over 4+ clients were lost when the sum was rebalanced (bounds of ~1e75, no Chebyshev evaluation).

### Removed
- `secure_trimmed_mean` (a registered stub that always raised), the unused `SecureFedAvg`, the `per_layer` chunking strategy, and `setup.py` (metadata lives in `pyproject.toml`).
- The FHE graph API (`FHEComputationGraph`, `FHEGraphBuilder`, `CommonGraphPatterns`, `ModularAggregator`, `GraphBasedAggregator`, `CustomAggregatorBuilder`, `create_fedavg_aggregator`, `create_fairness_aggregator`) and the `aggregate_payloads` server path: custom aggregations are written with `cryptfed.compiler` instead. The graph-only examples were removed and the payload examples ported to the compiler.

### Added
- `cryptfed.compiler`: custom aggregation rules written as Python functions (`@aggregation`), compiled into optimised graphs (scalar fusion, polynomial re-synthesis, Huffman rebalancing, cost-based choice, lazy relinearisation, merged rotations) and run with `CrypTFed(custom_aggregation=...)`; the context is sized for the compiled rule. Encrypted client metrics, `approx`/`poly`, `divide_at_decryption`.
- BFV/BGV custom aggregations: exact fixed-point lowering (integer scales, exact sample-count fractions, plaintext modulus sized by interval analysis from `value_bound`, noise-aware depth, automatic input precision), single-key and threshold.
- Integer managers: `configure_integer()`, `ring_dim_for()`, `decrypt_raw()`; every manager has `encrypt_scalar()` (a scalar in every slot), used for encrypted client metrics.
- CKKS managers: `configure_ckks()` and `ring_dim_for_depth()`; decryption of raw ciphertexts.
- Benchmark metrics for the FHE cost breakdown: `Encryption Time` (per client), `Decryption Time`, `Key Generation Time`, and per round `Round Aggregation Time` and `Round Time`.
- MIT `LICENSE` file, a pytest suite (runs on Keras 3 + PyTorch when TensorFlow is unavailable), `CrypTFed.setup_session()`, and a server-side update hook for aggregators.

## [0.1.0] - 2025-10-28

### Initial Release

#### Added
- **Core Federated Learning Framework**
  - `CrypTFed` main orchestrator class
  - `FederatedServer` with zero-knowledge design
  - `FederatedClient` with Byzantine behavior simulation
  - Client sampling and round management

- **Homomorphic Encryption Support**
  - CKKS scheme for approximate arithmetic
  - BFV/BGV schemes for exact arithmetic
  - Threshold cryptography (multi-party decryption)
  - OpenFHE integration with openfhe-numpy

- **Byzantine-Robust Aggregation**
  - Krum and Multi-Krum algorithms
  - FLAME (clustering-based defense)
  - FoolsGold (Sybil-resistant aggregation)
  - Trimmed Mean (statistical robustness)
  - FedProx with proximal term

- **Attack Simulations**
  - Sign flipping attacks
  - Gradient ascent attacks
  - Random noise injection
  - Label shuffling attacks

- **Benchmarking System**
  - Comprehensive metrics collection
  - FHE performance tracking
  - Network bandwidth monitoring
  - Model quality assessment
  - Memory usage profiling
  - CSV export functionality

- **Example Suite**
  - Level 1: Basic MNIST, CIFAR-10, tabular data
  - Level 2: Threshold FHE, scheme comparisons
  - Level 3: Byzantine robustness, real datasets

- **Documentation**
  - Complete API documentation
  - Progressive example tutorials
  - Installation and setup guides

#### Features
- **Privacy-Preserving**: Server never sees plaintext models
- **Scalable**: Supports 5-50+ clients efficiently
- **Flexible**: Compatible with TensorFlow/Keras models
- **Research-Ready**: Comprehensive attack and defense evaluation
- **Production-Ready**: Professional error handling and logging

#### Supported Datasets
- MNIST (handwritten digits)
- CIFAR-10 (natural images)
- UCI Adult (census income)
- ACS Income (American Community Survey)
- Synthetic tabular data

#### Technical Specifications
- **Python**: 3.8+ support
- **TensorFlow**: 2.8+ compatibility
- **FHE**: OpenFHE backend
- **Cryptography**: Single-key and threshold modes
- **Performance**: Optimized for real-world deployment

### Project Cleanup
- Removed legacy DP-SGD integration attempts
- Cleaned up dependencies and package structure
- Added professional packaging and distribution setup
- Comprehensive code organization and documentation

---

## Roadmap

### Planned Features
- **Additional FHE Schemes**: TFHE, FHEW support
- **More Aggregators**: Secure aggregation variants
- **Enhanced Attacks**: Model poisoning, backdoor attacks
- **Differential Privacy**: DP-SGD integration (stable version)
- **Distributed Computing**: Multi-node deployment support
- **Advanced Benchmarks**: Latency, throughput analysis

### Known Issues
- Linux x86_64 with CPython 3.10 or 3.12 only, and OpenFHE 1.5.x only (see the README).
- Threshold decryption needs a share from every key holder (n-of-n): a missing key holder blocks decryption.
- Custom CKKS aggregations: the compiler's last-level limits were measured on OpenFHE 1.5.1 with a 50-bit scale. Rules whose outputs exceed about 2^35 get a warning at setup and fail at decryption.
- Large models need significant memory under FHE, and run time grows with model size and client count.

---

## Version Numbering

- **Major.Minor.Patch** (e.g., 1.0.0)
- **Major**: Breaking API changes
- **Minor**: New features, backward compatible
- **Patch**: Bug fixes, minor improvements
