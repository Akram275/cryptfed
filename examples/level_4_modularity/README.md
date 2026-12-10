# Level 4: Payloads and Custom Aggregations

Clients can send more than their model: local metrics, encrypted or in
plaintext, travel in a payload next to the encrypted update. A custom
aggregation is a Python function that reads them; CrypTFed compiles it into an
optimised homomorphic circuit (CKKS, BFV or BGV) and sizes the encryption
parameters for it.

## Examples

1. **`basic_payload.py`** - Creating and inspecting client payloads with mixed encrypted/plaintext data
2. **`inspect_compiled_aggregation.py`** - What the compiler makes of a few rules under CKKS, BFV and BGV, and the errors for rules that cannot run under FHE (no training)
3. **`custom_aggregation_function.py`** - Accuracy-weighted averaging with a plaintext metric on CIFAR-10; pass `bfv` or `bgv` to run it with exact integer arithmetic
4. **`compiled_custom_aggregation.py`** - Loss-weighted averaging with an encrypted validation loss on MNIST
5. **`fairness_spd_weighted_aggregation.py`** - ACSIncome, threshold CKKS: clients weighted by exp(-5 * SPD), with SPD encrypted (needs `folktables`)

## Running the Examples

```bash
cd examples/level_4_modularity
python inspect_compiled_aggregation.py
python custom_aggregation_function.py bfv
```

## Writing a rule

```python
from cryptfed.compiler import aggregation, divide_at_decryption

@aggregation(metrics={'val_loss': 'encrypted'})
def loss_weighted(r):
    num, den = 0, 0
    for c in r.clients:
        w = c.weight * (4.0 - c['val_loss'])      # encrypted
        num, den = num + w * c.model, den + w
    return divide_at_decryption(num, den)
```

Clients send the metric through their payload:

```python
client = FederatedClient(..., use_payload_mode=True,
                         custom_metrics_fn=lambda model, val, **kw: {'val_loss': model.evaluate(*val, verbose=0)[0]})
client.add_payload_item_config('val_loss', 'statistic', encrypt=True)
CrypTFed(..., fhe_scheme='ckks', custom_aggregation=loss_weighted)
```

See the "Custom Aggregations" section of the main README for what a rule can
compute and how BFV/BGV differ from CKKS.
