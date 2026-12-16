"""A PyTorch model trained with encrypted aggregation, without TensorFlow.

Ten clients hold label-skewed shares of CIFAR-10 (Dirichlet, alpha = 0.5) and
train a small PyTorch CNN. The server aggregates their models under threshold
CKKS with 3 key holders, any 2 of which can decrypt (2-of-3).

model_fn returns a plain torch.nn.Module, which CrypTFed trains with
cross-entropy and Adam. Wrap it in cryptfed.TorchModel to choose another loss,
optimizer or device, e.g. TorchModel(CifarCNN(), optimizer='sgd', device='cuda').

    pip install -e ".[torch]"
    python examples/pytorch_cifar10.py              # 10 rounds
    python examples/pytorch_cifar10.py --quick      # 2 rounds on a subset

CIFAR-10 is read from $CRYPTFED_DATA/cifar-10-batches-py (default
~/cryptfed_data), from the Keras cache, or downloaded (170 MB) into
$CRYPTFED_DATA.
"""

import argparse
import os
import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cryptfed import CrypTFed, as_model
from cryptfed.data import dirichlet_split, make_clients

URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
SEED = 0


class CifarCNN(nn.Module):
    """122,570 parameters, as the Keras CNN of the other CIFAR-10 example."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3), nn.ReLU(),
        )  # fmt: skip
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


def model_fn():
    return CifarCNN()


def _batches_dir() -> Path:
    data = Path(os.environ.get('CRYPTFED_DATA', Path.home() / 'cryptfed_data'))
    for d in (
        data / 'cifar-10-batches-py',
        Path.home() / '.keras/datasets/cifar-10-batches-py',
        Path.home() / '.keras/datasets/cifar-10-batches-py-target/cifar-10-batches-py',
    ):
        if (d / 'test_batch').exists():
            return d
    data.mkdir(parents=True, exist_ok=True)
    archive = data / 'cifar-10-python.tar.gz'
    print(f"Downloading CIFAR-10 to {data} ...")
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(data, filter='data')
        except TypeError:  # Python < 3.10.12 has no extraction filters
            tar.extractall(data)
    archive.unlink()
    return data / 'cifar-10-batches-py'


def load_cifar10():
    """(x_train, y_train), (x_test, y_test): float32 images in NCHW layout, scaled to [0, 1]."""

    def read(path):
        with open(path, 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
        return batch[b'data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0, np.array(batch[b'labels'])

    d = _batches_dir()
    parts = [read(d / f'data_batch_{i}') for i in range(1, 6)]
    x_train, y_train = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    return (x_train, y_train), read(d / 'test_batch')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--quick', action='store_true', help='2 rounds on 10,000 training images')
    args = parser.parse_args()

    torch.manual_seed(SEED)
    (x_train, y_train), test = load_cifar10()
    rounds = args.rounds
    if args.quick:
        x_train, y_train, rounds = x_train[:10000], y_train[:10000], 2

    parts = dirichlet_split(y_train, num_clients=10, alpha=0.5, seed=SEED)
    clients = make_clients(x_train, y_train, parts, model_fn, local_epochs=1, local_lr=1e-3, deterministic_seed=SEED)
    orchestrator = CrypTFed(
        model_fn,
        clients,
        test,
        use_fhe=True,
        fhe_scheme='threshold_ckks',
        crypto_setting='threshold',
        threshold_parties=3,
        decryption_threshold=2,
        num_rounds=rounds,
        seed=SEED,
    )
    model = orchestrator.run()  # the CifarCNN after the last aggregation
    loss, accuracy = as_model(model).evaluate(*test)
    print(f"Test accuracy after {rounds} rounds: {100 * accuracy:.1f}% (loss {loss:.3f})")


if __name__ == '__main__':
    main()
