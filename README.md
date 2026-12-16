# CrypTFed: Privacy-Preserving Federated Learning with Homomorphic Encryption

[![tests](https://github.com/Akram275/cryptfed/actions/workflows/tests.yml/badge.svg)](https://github.com/Akram275/cryptfed/actions/workflows/tests.yml)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![Models](https://img.shields.io/badge/models-Keras%20%7C%20PyTorch-orange.svg)](https://github.com/Akram275/cryptfed/blob/main/cryptfed/models.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/Akram275/cryptfed/blob/main/LICENSE)

**CrypTFed** is a research library for federated learning in which the server
aggregates the clients' models without ever decrypting them. Clients encrypt
their models with fully homomorphic encryption (FHE, through OpenFHE), the
server combines the ciphertexts, and only the aggregate is decrypted, by the
clients that hold the key. Aggregation rules are written as ordinary Python
functions and compiled into optimised FHE circuits, including Byzantine-robust
rules such as the coordinate-wise median and Krum. Sessions are simulated in
one process, which makes it a tool to prototype and measure encrypted
aggregation rather than a deployment framework.

This project was supported by the French ANR project ANR-22-CE39-0002 EQUIHID.

## Key Features

- **Keras or PyTorch models**: `model_fn` returns a compiled Keras model
  (TensorFlow or Keras 3) or a `torch.nn.Module`; the encryption and the
  aggregation only see weight vectors and do not depend on the framework.
- **Six FHE configurations behind one argument**: CKKS, BFV and BGV, each with a
  single key shared by the clients or a threshold key that no party holds.
- **t-of-n threshold decryption**: any t of the n key holders decrypt
  (Shamir sharing after Mouchet et al.), with dropouts simulated per client.
- **An aggregation compiler**: write a rule in Python, get a depth-optimised
  circuit and an encryption context sized for it. FedAvg itself is compiled
  this way (depth 1, smallest secure ring).
- **Encrypted robust aggregation**: comparisons, sorting networks and
  selection by score compile the median, the trimmed mean, Krum and
  Multi-Krum on ciphertexts, with interactive refreshes under threshold CKKS.
- **Plaintext references**: Krum, Multi-Krum, median, trimmed mean, FLAME,
  FoolsGold, FedProx and FedAvgM, and four client attacks.
- **GPU aggregation (experimental)**: `CrypTFed(fhe_device="gpu")` evaluates
  compiled CKKS aggregations with FIDESlib: 6-38x faster than the CPU for
  deeper arithmetic rules, up to 3x for comparison rules, slower for plain FedAvg
  (see [docs/gpu.md](https://github.com/Akram275/cryptfed/blob/main/docs/gpu.md)).
- **Built-in benchmarking**: every phase (key generation, encryption,
  aggregation, refresh, decryption, upload size, accuracy) is logged and
  exported to CSV.
- **Use cases as examples**: non-IID CIFAR-10, cross-silo census data with an
  encrypted fairness metric, robust aggregation, scaling (see Examples).

## Installation

**Requirements.** Linux x86_64 with glibc 2.34 or newer (e.g. Ubuntu 22.04+) and
CPython 3.10 or 3.12: `openfhe-numpy` publishes wheels only for these, so
`pip install` fails elsewhere (macOS, Windows, Python 3.11 or 3.13) unless
OpenFHE is built from source. OpenFHE is pinned to 1.5.x (installed
automatically), the version on which the compiler's CKKS limits were measured.

```bash
python3 -m venv venv && source venv/bin/activate
pip install "cryptfed[torch]"        # PyTorch models; or "cryptfed[tensorflow]" for Keras on TensorFlow
```

The `tensorflow` and `torch` extras choose the framework of your models; the
FHE side needs neither. TensorFlow needs a CPU with AVX. Elsewhere, Keras
models run on Keras 3 with the PyTorch backend: `pip install "cryptfed[torch]" keras`
and `export KERAS_BACKEND=torch`.

To run the examples and the tests, or to change the code, install from a clone:

```bash
git clone https://github.com/Akram275/cryptfed.git
cd cryptfed
pip install -e ".[dev,torch]"
python verify_installation.py       # checks that the FHE schemes load
```

**Troubleshooting.** If `import openfhe` fails with a missing shared library
(`libOPENFHE*.so`), typically with an OpenFHE built from source, run
`source set_pythonpath.sh`, which adds the repository to `PYTHONPATH` and the
OpenFHE libraries to `LD_LIBRARY_PATH`. Without OpenFHE the package still
imports, with a warning, and only plaintext sessions work.

**Tests.** `pip install -e ".[dev]" && python -m pytest tests` runs 370
tests, including end-to-end sessions for every scheme (about 10 minutes on 4
cores). `-m "not slow"` skips the six longest ones, and the GPU tests skip
themselves without a GPU. GitHub Actions runs the linters and the tests with
TensorFlow on every push (without the slow tests) and every week (all of them).

**Linting.** The dev extras also install the checks the code passes:
`ruff check cryptfed tests examples`, `black --check cryptfed tests examples`
and `mypy cryptfed` (settings in `pyproject.toml`).

## Quick Start

### Encrypted Federated Learning
```python
import tensorflow as tf                     # or: import keras (Keras 3)
from cryptfed import CrypTFed
from cryptfed.data import iid_split, make_clients

def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

# Five clients with an IID share of the data each
clients = make_clients(x_train, y_train, iid_split(len(x_train), num_clients=5), create_model,
                       local_epochs=1)

orchestrator = CrypTFed(
    model_fn=create_model,
    clients=clients,
    test_data=(x_test, y_test),
    crypto_setting="threshold",          # no single party can decrypt
    fhe_scheme="threshold_ckks",         # or "ckks", "bfv", "bgv", "threshold_bfv", ...
    threshold_parties=3,                 # 3 key holders...
    decryption_threshold=2,              # ...any 2 of which can decrypt
    num_rounds=10,
)
final_model = orchestrator.run()          # the server only ever sees ciphertexts
orchestrator.evaluate_and_export("results/run.csv")   # cost of every phase, per event and per round
```

### PyTorch Models
`model_fn` can return a `torch.nn.Module` instead. CrypTFed trains it with
cross-entropy and Adam on the clients' NumPy data, and `run()` returns the
module after the last aggregation:

```python
from torch import nn
from cryptfed import CrypTFed, TorchModel

def create_model():
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))   # logits
    # or, to choose the loss, the optimizer or the device:
    # return TorchModel(net, loss=nn.CrossEntropyLoss(), optimizer="sgd", device="cuda")

clients = make_clients(x_train, y_train, iid_split(len(x_train), num_clients=5), create_model,
                       local_epochs=1)
module = CrypTFed(model_fn=create_model, clients=clients, test_data=(x_test, y_test),
                  fhe_scheme="ckks", num_rounds=10).run()
```

The weights CrypTFed encrypts are the floating-point entries of the module's
`state_dict` (parameters and batch-norm statistics). See
`examples/pytorch_cifar10.py` for a CNN on CIFAR-10 under threshold CKKS, and
`cryptfed/models.py` for the details.

### Byzantine-Robust Aggregation on Encrypted Updates
```python
from cryptfed.compiler import aggregation, median

# Clients 0 and 1 send sign-flipped models
clients = make_clients(x_train, y_train, iid_split(len(x_train), num_clients=7), create_model,
                       local_epochs=1,
                       per_client=lambda name, idx: dict(byzantine=name in ("client_0", "client_1"),
                                                         attack_type="sign_flipping"))

@aggregation(value_bound=1.0)
def coordinate_median(r):
    # Comparisons are polynomials valid on the declared domain (see the Security Model)
    return median([c.model for c in r.clients], domain=(-1.0, 1.0))

orchestrator = CrypTFed(model_fn=create_model, clients=clients, test_data=(x_test, y_test),
                        crypto_setting="threshold", fhe_scheme="threshold_ckks", threshold_parties=3,
                        custom_aggregation=coordinate_median, num_rounds=5)
```

The median needs several refreshes per round, which the three key holders run
interactively, so a round takes minutes rather than seconds. The plaintext
references run with `use_fhe=False` and `aggregator_name="median"`, `"krum"`,
`"flame"`, ... (see Supported Algorithms).

### Custom Aggregations

Write the rule as a Python function of the round, and CrypTFed compiles it into
an optimised FHE circuit and sizes the encryption context for it:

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

Encrypted values support `+`, `-`, `*`, division by plaintext numbers, slot sums
(`sum_slots`, `dot`, `norm_sq`, `mean`), polynomials (`poly`) and approximations
of any function on a declared range (`approx`). Comparisons (`absolute`, `sign`,
`minimum`, `maximum`, `clip`), order statistics (`sort`, `median`,
`trimmed_mean`, `max_of`, ...) and selection by score (`argmin`, `smallest`,
`select`) make the coordinate-wise median, the trimmed mean, Krum and
Multi-Krum a few lines each. The compiler fuses constants, rewrites polynomials
with depth-optimal evaluators, rebalances products and picks the cheapest
candidate for the ring its depth needs: on the rule above this takes the
circuit from depth 12 to 5 and the aggregation from about 31 s to 3.2 s.

Rules run under every scheme (comparisons need CKKS) or in NumPy with
`use_fhe=False`. Rules deeper than one context, such as a median, run under
threshold CKKS, where the key holders refresh ciphertexts interactively.
[docs/aggregation_compiler.md](https://github.com/Akram275/cryptfed/blob/main/docs/aggregation_compiler.md) describes every
construct, how it is compiled, and the limits of each scheme.

## Examples

The [examples](https://github.com/Akram275/cryptfed/blob/main/examples/README.md) are use cases that double as experiments:

- [`quickstart.py`](https://github.com/Akram275/cryptfed/blob/main/examples/quickstart.py) - encrypted FedAvg under CKKS in 30 lines
- [`pytorch_cifar10.py`](https://github.com/Akram275/cryptfed/blob/main/examples/pytorch_cifar10.py) - a PyTorch CNN on label-skewed CIFAR-10 under 2-of-3 threshold CKKS, without TensorFlow
- [`fhe_schemes.py`](https://github.com/Akram275/cryptfed/blob/main/examples/fhe_schemes.py) - BFV, BGV and CKKS, single-key and threshold, and where the cost goes
- [`noniid_cifar10.py`](https://github.com/Akram275/cryptfed/blob/main/examples/noniid_cifar10.py) - 20 label-skewed clients on CIFAR-10: FedAvg, FedAvgM, FedProx and an encrypted loss-weighted rule
- [`income_fairness.py`](https://github.com/Akram275/cryptfed/blob/main/examples/income_fairness.py) - 20 US states predict income, weighted by an encrypted fairness metric (threshold CKKS)
- [`robust_aggregation.py`](https://github.com/Akram275/cryptfed/blob/main/examples/robust_aggregation.py) - encrypted median, trimmed mean and Krum against malicious clients
- [`client_quality.py`](https://github.com/Akram275/cryptfed/blob/main/examples/client_quality.py) - clients with noisy labels down-weighted by their encrypted validation loss (CKKS, BFV, BGV)
- [`scaling.py`](https://github.com/Akram275/cryptfed/blob/main/examples/scaling.py) - cost for models of 16k to 2M parameters and 10 to 100 clients
- [`write_a_rule.py`](https://github.com/Akram275/cryptfed/blob/main/examples/write_a_rule.py) - writing aggregation rules and reading the compiler's report

`cryptfed.data` splits a dataset across clients (IID, Dirichlet label skew, or
natural groups such as regions or hospitals).

## Supported Algorithms

### FHE Schemes
- **CKKS**: Approximate arithmetic for real numbers
- **BFV/BGV**: Exact arithmetic on fixed-point encoded values (up to 16 fractional bits). Every aggregation, the built-in FedAvg included, sizes the plaintext modulus for its own `value_bound` (8 by default for FedAvg: pass `aggregator_args={"value_bound": ...}` for models with larger weights)
- **Threshold variants**: Dealer-free multiparty keys; decryption by any `decryption_threshold` of the key holders

### Aggregation Methods
| `aggregator_name` | Runs on | Byzantine robust | Description |
|-------------------|---------|------------------|-------------|
| `auto` | FHE: `fedavg`; plaintext: `plaintext_fedavg` | No | Weighted federated averaging |
| `fedavg` (also `ckks_fedavg`, `integer_fedavg`) | FHE (any scheme) or plaintext | No | Weighted FedAvg, compiled like a custom rule: depth 1, context sized for it |
| `fedavgm` | FHE (any scheme) or plaintext | No | FedAvg with server momentum |
| `fed_prox` | Plaintext | No | FedProx: proximal term on clients (`proximal_mu` also works with any aggregator) |
| `secure_krum` | FHE (CKKS) | Yes | Krum on encrypted updates; decryptors learn pairwise distances |
| `krum`, `multi_krum` | Plaintext | Yes | Distance-based selection (Blanchard et al., 2017) |
| `median`, `trimmed_mean` | Plaintext | Yes | Coordinate-wise robust statistics |
| `flame` | Plaintext | Yes (backdoors) | Clustering, clipping and noising (Nguyen et al., 2022) |
| `fools_gold` | Plaintext | Yes (sybils) | Similarity-based reweighting (Fung et al., 2020) |
| `custom_aggregation=` | FHE (any scheme) or plaintext | Depends on the rule | Your own rule, compiled (see Custom Aggregations) |
| `custom_aggregation=` with `median`, `trimmed_mean`, `argmin`/`select` | FHE (CKKS; threshold for deep rules) | Yes, within declared bounds | Coordinate-wise median and trimmed mean, Krum and Multi-Krum on encrypted updates ([examples/robust_aggregation.py](https://github.com/Akram275/cryptfed/blob/main/examples/robust_aggregation.py)) |
| `custom_aggregation=bulyan_rule(...)`, `flame_rule(...)`, `foolsgold_rule(...)` | FHE (threshold CKKS) or plaintext | Yes, within declared bounds | Bulyan, FLAME (without its noise) and FoolsGold (one-round history) on encrypted updates, from `cryptfed.compiler.rules` |

"Plaintext" aggregators run with `use_fhe=False`, or with `use_fhe=True` and
`allow_individual_decryption=True` (see the Security Model).

### Attack Simulations
Set per client with `FederatedClient(byzantine=True, attack_type=...)`:
- `sign_flipping`: sends the negated model
- `gradient_ascent`: trains with a negated learning rate
- `random_noise`: adds Gaussian noise to the model (`attack_args={"scale": ...}`)
- `label_shuffling`: trains on shuffled labels

## Benchmarking & Metrics

CrypTFed provides comprehensive benchmarking across multiple dimensions:

- **FHE Performance**: Encryption/decryption times, key generation, refreshes
- **Network Overhead**: Ciphertext sizes, bandwidth usage, key-share traffic
- **Model Quality**: Accuracy, loss, convergence rates
- **System Resources**: Memory usage, computation time

Every event is stored with its round, the component that logged it, the metric, a value
and a unit. After a session:

```python
bm = orchestrator.server.benchmark_manager
bm.summarize()                       # count, mean, std, min, max, sum per metric
bm.per_round()                       # one row per round, one column per metric
bm.export_all("results/run.csv")     # run.csv (every event), run_summary.csv, run_rounds.csv
bm.plot_round_comparison("Encryption Time", save_path="figs/encryption.png")
```

`orchestrator.evaluate_and_export("run.csv")` writes the same three files. Missing folders
are created, and every plot returns the figure when no `save_path` is given.

Custom metrics are computed by the orchestrator after every round (or once at the end):

```python
from cryptfed.core.benchmark_manager import BenchmarkManager, BenchmarkProfile

bm = BenchmarkManager()
bm.register_metric("Weight Norm",
                   lambda weights: sum(float((w ** 2).sum()) for w in weights) ** 0.5,
                   BenchmarkProfile.MODEL_PERFORMANCE, requires=["weights"])
orchestrator = CrypTFed(..., benchmark_manager=bm)
```

A `round_end` metric can ask for `round_num`, `clients`, and, when test data is given,
`model`, `weights`, `accuracy` and `loss`. Passing `profiles=[...]` to `BenchmarkManager`
logs only the metrics of those profiles.

## Security Model

CrypTFed is a single-process simulation: all parties run in one Python process
and "sending" is a function call. What each party can learn is:

| Setting | Who holds the secret key | Who decrypts | Server sees |
|---------|--------------------------|--------------|-------------|
| `use_fhe=False` | - | - | every client update in the clear |
| `single_key` | all clients share one key pair, generated by the first client | one key-sharing client | ciphertexts and the public key only |
| `threshold` | the first `threshold_parties` clients hold shares (dealer-free OpenFHE multiparty key generation) | any `decryption_threshold` of the key holders (default: all of them) | ciphertexts, public key and public key-shares only |

- **The global model is not secret from the clients**: it is decrypted every round and sent to the participating clients for local training.
- **Threshold decryption is t-of-n** among the key holders, with `decryption_threshold=t` (default n). Any t key holders decrypt and refresh together, and any t - 1 learn nothing about the key. With t < n the key holders re-share the joint key among themselves at setup (see below), over private channels between key holders, never through the server. Key generation needs every key holder.
- **In single-key mode any client can decrypt any other client's update** if it obtains the ciphertext: the protection is against the server.
- **Aggregators that need plaintext updates** (Krum, median, FLAME, ...) can only be combined with `use_fhe=True` through `allow_individual_decryption=True`, which decrypts every update individually (the decryptors see each update).
- **SecureKrum** keeps updates encrypted, but the decryptors learn all pairwise squared distances between updates, and the server learns which client was selected.

Details of the two sharings (`threshold_sharing='shamir'`, the default, after
Mouchet, Bertrand and Hubaux, or `'replicated'`), their costs, dropout
simulation and assumptions are in [docs/threshold.md](https://github.com/Akram275/cryptfed/blob/main/docs/threshold.md).

## Limitations

- **Simulation only.** Clients, server and key holders run on one machine,
  and network latency is not modelled. Timings measure computation, not a
  deployment. Local training can run in worker processes
  (`CrypTFed(client_workers=k)`, or `--client-workers k` in the examples),
  which gives the same results as training one client after the other. The
  speed-up depends on the model and on how busy the machine is (up to 4x for
  LeNet-5 on an idle machine, 1.5x on a heavily loaded one).
- **Supervised models on NumPy data.** Keras models (TensorFlow 2.8+, or
  Keras 3 on any backend) and PyTorch modules are trained on in-memory NumPy
  arrays with a fixed batch size of 32. PyTorch modules get a standard loop
  (one loss, one optimizer); other training loops need a custom
  `cryptfed.models.ModelAdapter`.
- **Declared bounds are trusted.** Comparisons and approximations are only
  correct on the ranges a rule declares, and CrypTFed does not yet check that
  a malicious client's encrypted inputs respect them.
- **Honest-but-curious parties.** The server and the key holders follow the
  protocol. Key generation needs every key holder online. CrypTFed adds no
  countermeasure against CPA-D attacks on CKKS decryption results.
- **CPU by default.** Comparison-based rules (median, Krum) take minutes per
  aggregation on the CPU. The experimental GPU path (`fhe_device="gpu"`) runs
  compiled CKKS aggregations only and needs a FIDESlib build
  ([docs/gpu.md](https://github.com/Akram275/cryptfed/blob/main/docs/gpu.md)); BFV/BGV and the plaintext aggregators stay on
  the CPU.
- **Platforms.** Linux x86_64 with CPython 3.10 or 3.12 (see Installation).

## Protocol State Machine

The orchestrator, the server and every client run a state machine that checks,
at runtime, that the protocol steps happen in the expected order (an invalid
transition raises at once) and records an audit trail of every transition. It
is always on. It checks the simulation's control flow, and is not a formal
verification of the protocol or of its security.

```python
orchestrator.run()
audit = orchestrator.protocol_coordinator.generate_audit_report()   # JSON-serialisable
```

[`examples/protocol_state_machine_demo.py`](https://github.com/Akram275/cryptfed/blob/main/examples/protocol_state_machine_demo.py)
prints the states and transitions of a session.

## Architecture

```
cryptfed/
├── __init__.py     CrypTFed orchestrator: setup, rounds, decryptions, evaluation
├── core/           clients, server, threshold channel and Shamir sharing,
│                   payloads, protocol state machine, benchmark manager
├── fhe/            one manager per scheme (CKKS, BFV, BGV, single-key and threshold)
├── compiler/       rule language, IR, optimisation passes, cost model,
│                   comparisons and order statistics, encrypted runtime
├── aggregators/    built-in rules (compiled FedAvg/FedAvgM, SecureKrum)
│                   and plaintext reference aggregators
└── data.py         IID, Dirichlet and group splits of a dataset into clients
```

## License

MIT, see [LICENSE](https://github.com/Akram275/cryptfed/blob/main/LICENSE). Changes between versions are listed in the
[CHANGELOG](https://github.com/Akram275/cryptfed/blob/main/CHANGELOG.md).
