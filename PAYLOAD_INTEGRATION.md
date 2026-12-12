# Payloads and Custom Aggregations

Clients can send more than their model update: local metrics (accuracy, loss,
a fairness score, ...) travel next to it in a `ClientPayload`, each item
encrypted or in plaintext. Custom aggregation rules read them.

## Clients

```python
client = FederatedClient(
    client_id="client_0", x_train=x, y_train=y, model_fn=model_fn,
    use_payload_mode=True,                 # return a ClientPayload instead of (update, weight)
    validation_data=(x_val, y_val),        # adds local_accuracy and local_loss (plaintext)
    custom_metrics_fn=my_metrics,          # extra metrics: (model, validation_data, previous_weights=...) -> dict
)
client.add_payload_item_config('local_spd', 'statistic', encrypt=True)   # send this metric encrypted
```

Metrics are sent in plaintext unless configured with `encrypt=True`. An
encrypted metric is one ciphertext holding the value in every slot
(`encrypt_scalar`), so it can multiply a whole encrypted model.

Without `use_payload_mode` a client returns the `(update, weight)` tuple used by
the built-in aggregators; the orchestrator accepts both and converts payloads
to tuples for them.

## Custom aggregations

A rule is a Python function decorated with `@aggregation`, passed to
`CrypTFed(custom_aggregation=...)`. It declares the metrics it reads and how
they are sent:

```python
from cryptfed.compiler import aggregation, approx, divide_at_decryption

@aggregation(metrics={'local_spd': 'encrypted'})
def spd_weighted(r):
    num, den = 0, 0
    for c in r.clients:
        w = approx(lambda s: np.exp(-5 * s), c['local_spd'], domain=(0, 1))
        num, den = num + w * c.model, den + w
    return divide_at_decryption(num, den)
```

In the rule, `c.model` and encrypted metrics are encrypted values, `c.weight`
(sample count) and plaintext metrics are numbers. The orchestrator checks every
round that each client sent the declared metrics, encrypted as declared.

The rule is compiled for the session's scheme (see the main README, "Custom
Aggregations"): the compiler optimises the circuit, sizes the context before
key generation, and recompiles every round with that round's plaintext values.
`compile_aggregation(rule, num_clients, model_size, scheme=...).explain()`
shows the result without running a session.

## Examples

In `examples/`:

1. **payloads.py** - building and inspecting payloads
2. **write_a_rule.py** - compiler reports for CKKS, BFV and BGV, comparisons and refreshes
3. **client_quality.py** - loss-weighted averaging (encrypted metric), CKKS, BFV and BGV
4. **income_fairness.py** - fairness-weighted averaging (encrypted SPD, threshold CKKS)
5. **noniid_cifar10.py** - loss-weighted averaging under label skew (encrypted metric)
