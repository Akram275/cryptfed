"""
Level 4 Example: a custom aggregation written in Python and compiled for CKKS
=============================================================================

Each client reports its validation loss *encrypted*. The server weights every
update by n_i * exp(-loss_i) and normalises by the sum of the weights, without
ever seeing a loss or an update: exp is replaced by a polynomial on the declared
range, the division happens after decryption, and the compiler turns the rule
into a shallow CKKS circuit and sizes the encryption parameters for it.

One client trains on shuffled labels (a stand-in for a client with very noisy
labels); its high loss gives it a small weight. Client-reported metrics are
only as honest as the clients: this weighting is for heterogeneous honest
clients, not a defence against malicious ones.
"""
import os
import random

import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import tensorflow as tf
from tensorflow.keras import layers, models

from cryptfed import CrypTFed
from cryptfed.compiler import aggregation, approx, compile_aggregation, divide_at_decryption
from cryptfed.core.federated_client import FederatedClient

SEED, NUM_CLIENTS, NOISY_CLIENTS = 42, 5, 1


@aggregation(metrics={'val_loss': 'encrypted'})
def loss_weighted(r, temperature=1.0):
    num, den = 0, 0
    for c in r.clients:
        w = c.weight * approx(lambda l: np.exp(-l / temperature), c['val_loss'], domain=(0, 5))
        num = num + w * c.model
        den = den + w
    return divide_at_decryption(num, den)


def create_model():
    tf.random.set_seed(SEED)
    model = models.Sequential([
        layers.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def validation_loss_fn(x_val, y_val):
    """The metric hook of one client: its loss on its own held-out data."""
    def metrics(model, validation_data=None, previous_weights=None):
        loss, _ = model.evaluate(x_val, y_val, verbose=0)
        return {'val_loss': float(loss)}
    return metrics


def make_clients(x_train, y_train):
    clients = []
    per_client = len(x_train) // NUM_CLIENTS
    for i in range(NUM_CLIENTS):
        x = x_train[i * per_client:(i + 1) * per_client]
        y = y_train[i * per_client:(i + 1) * per_client]
        split = int(0.9 * len(x))
        noisy = i < NOISY_CLIENTS
        client = FederatedClient(
            client_id=f"client_{i}", model_fn=create_model,
            x_train=x[:split], y_train=y[:split], local_epochs=1, deterministic_seed=SEED,
            byzantine=noisy, attack_type="label_shuffling" if noisy else None,
            use_payload_mode=True,
            custom_metrics_fn=validation_loss_fn(x[split:], y[split:]))
        # Send the metric encrypted, as the rule declares.
        client.add_payload_item_config('val_loss', 'statistic', encrypt=True)
        clients.append(client)
    return clients


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # What the compiler does with the rule, before any key is generated.
    model_size = sum(w.size for w in create_model().get_weights())
    print(compile_aggregation(loss_weighted, num_clients=NUM_CLIENTS, model_size=model_size).explain())

    orchestrator = CrypTFed(
        model_fn=create_model,
        clients=make_clients(x_train, y_train),
        test_data=(x_test, y_test),
        fhe_scheme="ckks",              # or "threshold_ckks" with crypto_setting="threshold"
        custom_aggregation=loss_weighted,
        num_rounds=3,
    )
    final_model = orchestrator.run()
    loss, accuracy = final_model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy with loss-weighted aggregation: {accuracy:.4f}")
    print(orchestrator.server.aggregator.last_stats)
