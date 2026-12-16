# Examples

Each example is one script. The use cases double as experiments: they take
configuration names on the command line, write a JSON summary of every run
(accuracy per round, cost of every protocol phase) to `examples/results/`, and
accept `--quick` for a small run that checks that everything works.

| Script | What it shows | Time (full run, 8 CPU threads) |
|---|---|---|
| [`quickstart.py`](quickstart.py) | Encrypted FedAvg under CKKS in 30 lines | ~5 min |
| [`pytorch_cifar10.py`](pytorch_cifar10.py) | A PyTorch CNN (plain `torch.nn.Module`) on label-skewed CIFAR-10 under 2-of-3 threshold CKKS; needs only PyTorch, not TensorFlow (53.8% test accuracy after 10 rounds) | ~4 min |
| [`fhe_schemes.py`](fhe_schemes.py) | The same session under BFV, BGV and CKKS, single-key and threshold, and where the cost goes | ~10 min per scheme |
| [`noniid_cifar10.py`](noniid_cifar10.py) | 20 label-skewed clients on CIFAR-10 (Dirichlet split), client sampling, FedAvg, FedAvgM, FedProx and an encrypted loss-weighted rule | ~30 min per configuration |
| [`income_fairness.py`](income_fairness.py) | Cross-silo: 20 US states predict income (ACSIncome), weighted by an encrypted fairness metric under threshold CKKS | ~5 min per configuration |
| [`robust_aggregation.py`](robust_aggregation.py) | Malicious clients, against the encrypted median, trimmed mean and Krum (compiled rules, threshold CKKS with refreshes) | ~1 h per encrypted robust configuration |
| [`client_quality.py`](client_quality.py) | Clients with noisy labels, down-weighted by their encrypted validation loss, under CKKS, BFV and BGV | ~10 min per configuration |
| [`scaling.py`](scaling.py) | Cost of encrypted FedAvg for models of 16k to 2M parameters and 10 to 100 clients | ~1 h in total |
| [`write_a_rule.py`](write_a_rule.py) | Writing aggregation rules and reading the compiler's report (no training) | ~2 min |
| [`payloads.py`](payloads.py) | Building and inspecting client payloads (models plus metrics) | seconds |
| [`protocol_state_machine_demo.py`](protocol_state_machine_demo.py) | The protocol state machines and their audit trail | ~2 min |

## Running

```bash
pip install -e ".[dev,tensorflow]"   # from the repository root (the examples use tf.keras)
python examples/quickstart.py
python examples/robust_aggregation.py --list               # the configurations
python examples/robust_aggregation.py --quick none:median   # a small run
python examples/robust_aggregation.py sign_flipping:krum    # one full run
```

`income_fairness.py` needs `pip install folktables`. It downloads the 2018
census files of 20 states (about 1 GB) to `$CRYPTFED_DATA/acs`
(default `~/cryptfed_data/acs`).

## Use cases in more detail

**Heterogeneous clients (`noniid_cifar10.py`).** `cryptfed.data.dirichlet_split`
gives each of 20 clients a label-skewed share of CIFAR-10 (alpha = 0.1: about
three classes per client, alpha = 100: close to IID), and half of the clients
take part in each round. FedAvgM is a built-in encrypted aggregator, FedProx
only changes local training, and the loss-weighted rule is compiled: each
client sends the loss of the global model on its data, encrypted, and clients
that the model serves badly count more. The script reports the accuracy of the
final model on every client's own data as well as on the test set.

**Fairness across silos (`income_fairness.py`).** `cryptfed.data.group_split`
style: one client per state, with its own census records. Each state sends the
statistical parity difference between men and women of its local model,
encrypted, and the rule weights it by `exp(-lam * SPD)`. The server learns
neither the models nor the SPDs. The script reports the accuracy and the SPD of
the final model, overall and per state.

**Robust aggregation (`robust_aggregation.py`).** The median, the trimmed mean
and Krum are written with `median`, `trimmed_mean`, `sort`, `argmin` and
`select` (5 to 10 lines each) and run on encrypted models under threshold
CKKS. Their circuits are 100 to 250 levels deep, so the compiler refreshes the
ciphertexts with the key holders. A polynomial comparison is only correct
inside the domain the rule declares (`B`, `D` in the script), and an attacker
chooses its own inputs: the attacks used here stay inside the bounds, and
enforcing them against arbitrary attackers is still open.

**Scaling (`scaling.py`).** Clients train on a handful of synthetic samples,
so the measurements isolate the cryptography: client encryption time, upload
size, server aggregation and decryption, as the model grows to 2M parameters
and the federation to 100 clients.

## Writing your own rule

```python
from cryptfed.compiler import aggregation, approx, divide_at_decryption

@aggregation(metrics={'val_loss': 'encrypted'})
def loss_weighted(r):
    num, den = 0, 0
    for c in r.clients:
        w = c.weight * approx(lambda l: np.exp(-l), c['val_loss'], domain=(0, 5))
        num, den = num + w * c.model, den + w
    return divide_at_decryption(num, den)

CrypTFed(..., custom_aggregation=loss_weighted)
```

`write_a_rule.py` shows more rules, the compiler's report for each scheme, and
the errors of rules that cannot be compiled. The main README documents the
rule language.
