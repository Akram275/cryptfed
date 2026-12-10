"""
Quality-weighted aggregation with a plaintext client metric

Each client sends its encrypted model and, in plaintext, its accuracy on its
own validation split (FederatedClient adds `local_accuracy` to the payload
when it has validation data). The server averages the encrypted models with
weights proportional to these accuracies.

The rule is ordinary Python. Because the accuracies are plaintext, the
weights are plain numbers and the compiled aggregation only needs one
plaintext-times-ciphertext product per client, under CKKS, BFV or BGV:

    python custom_aggregation_function.py          # CKKS
    python custom_aggregation_function.py bfv      # exact integer arithmetic
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import tensorflow as tf
from tensorflow.keras import layers, models

from cryptfed import CrypTFed
from cryptfed.compiler import aggregation, compile_aggregation
from cryptfed.core.federated_client import FederatedClient

tf.get_logger().setLevel('ERROR')


@aggregation(metrics={'local_accuracy': 'plain'})
def accuracy_weighted(r):
    """Average of the client models, weighted by their local accuracy."""
    total = sum(c['local_accuracy'] for c in r.clients)
    return sum(c['local_accuracy'] / total * c.model for c in r.clients)


def create_simple_cnn():
    """Simple CNN for CIFAR-10"""
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def main():
    scheme = sys.argv[1] if len(sys.argv) > 1 else 'ckks'
    NUM_CLIENTS, NUM_ROUNDS, SAMPLES_PER_CLIENT = 2, 3, 800

    print("\n" + "=" * 70)
    print(f"Accuracy-weighted aggregation under {scheme.upper()}".center(70))
    print("=" * 70)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    y_train, y_test = y_train.flatten(), y_test.flatten()
    x_test, y_test = x_test[:500], y_test[:500]

    # Client 0 sees classes 0-4, client 1 classes 5-9: their accuracies differ.
    clients = []
    for i in range(NUM_CLIENTS):
        mask = (y_train < 5) if i == 0 else (y_train >= 5)
        x, y = x_train[mask][:SAMPLES_PER_CLIENT], y_train[mask][:SAMPLES_PER_CLIENT]
        split = int(0.8 * len(x))
        clients.append(FederatedClient(
            client_id=f"client_{i}", x_train=x[:split], y_train=y[:split], model_fn=create_simple_cnn,
            local_epochs=1, use_payload_mode=True,
            validation_data=(x[split:], y[split:])))   # gives local_accuracy

    model_size = sum(w.size for w in create_simple_cnn().get_weights())
    print("\nWhat the compiler makes of the rule:")
    print(compile_aggregation(accuracy_weighted, NUM_CLIENTS, model_size, scheme=scheme).explain())

    cryptfed = CrypTFed(
        model_fn=create_simple_cnn,
        clients=clients,
        test_data=(x_test, y_test),
        fhe_scheme=scheme,
        custom_aggregation=accuracy_weighted,
        num_rounds=NUM_ROUNDS,
    )
    model = cryptfed.run()

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nFinal test accuracy: {acc:.4f}  (loss {loss:.4f})")
    print(f"Last aggregation: {cryptfed.server.aggregator.last_stats}")


if __name__ == "__main__":
    main()
