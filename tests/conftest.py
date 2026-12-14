"""Shared fixtures for the CrypTFed test suite.

The suite runs with TensorFlow when it is installed. Without it (for example on
CPUs without AVX) it falls back to Keras 3 on the PyTorch backend, which is
enough because the library only relies on the Keras model API.
"""

import importlib.util
import os

if "KERAS_BACKEND" not in os.environ and importlib.util.find_spec("tensorflow") is None:
    os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pytest

try:
    import tensorflow as tf  # noqa: F401

    keras = tf.keras
except ImportError:
    import keras


def make_model(input_dim=8, hidden=8, num_classes=3):
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(hidden, activation="relu"),
            keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def make_data(n, input_dim=8, num_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(num_classes, input_dim)) * 3
    y = rng.integers(0, num_classes, size=n)
    x = centers[y] + rng.normal(size=(n, input_dim))
    return x.astype("float32"), y


def make_clients(n_clients, samples_per_client=64, model_fn=make_model, **client_kwargs):
    from cryptfed.core.federated_client import FederatedClient

    clients = []
    for i in range(n_clients):
        x, y = make_data(samples_per_client, seed=i)
        clients.append(
            FederatedClient(
                client_id=f"client_{i}", model_fn=model_fn, x_train=x, y_train=y, local_epochs=1, **client_kwargs
            )
        )
    return clients


@pytest.fixture
def model_fn():
    return make_model


@pytest.fixture
def test_data():
    return make_data(96, seed=123)
