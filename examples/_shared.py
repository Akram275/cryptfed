"""Helpers shared by the examples: datasets, models, and a session runner that
writes a JSON summary of each run (accuracy per round, cost per protocol phase).

The examples import this file, so run them from anywhere:
    python examples/robust_aggregation.py --quick
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorflow as tf  # noqa: E402

from cryptfed import CrypTFed  # noqa: E402

SEED = 2026
RESULTS = Path(__file__).resolve().parent / 'results'
DATA = Path(os.environ.get('CRYPTFED_DATA', Path.home() / 'cryptfed_data'))


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def fhe_settings(scheme, parties=3):
    """CrypTFed arguments for 'plaintext', 'ckks', 'bfv', 'bgv' or 'threshold_<scheme>'."""
    if scheme == 'plaintext':
        return dict(use_fhe=False)
    threshold = scheme.startswith('threshold_')
    return dict(
        use_fhe=True,
        fhe_scheme=scheme,
        crypto_setting='threshold' if threshold else 'single_key',
        threshold_parties=parties,
    )


# ------------------------------------------------------------------ datasets
def load_image_dataset(name):
    """MNIST, Fashion-MNIST or CIFAR-10 as float32 in [0, 1], with a channel axis."""
    loader = {
        'mnist': tf.keras.datasets.mnist,
        'fashion': tf.keras.datasets.fashion_mnist,
        'cifar10': tf.keras.datasets.cifar10,
    }[name]
    (x, y), (xt, yt) = loader.load_data()
    x, xt = (x / 255.0).astype('float32'), (xt / 255.0).astype('float32')
    if x.ndim == 3:
        x, xt = x[..., None], xt[..., None]
    return (x, y.ravel()), (xt, yt.ravel())


ACS_STATES = [
    'CA',
    'TX',
    'NY',
    'FL',
    'PA',
    'IL',
    'OH',
    'GA',
    'NC',
    'MI',
    'NJ',
    'VA',
    'WA',
    'AZ',
    'MA',
    'TN',
    'IN',
    'MO',
    'MD',
    'WI',
]
#: ACSIncome feature order (folktables): AGEP COW SCHL MAR OCCP POBP RELP WKHP SEX RAC1P
ACS_SEX = 8


def load_acs_income(states=ACS_STATES, year='2018'):
    """ACSIncome (Ding et al., NeurIPS 2021) per US state: {state: (x, y, sex)}.

    Features are scaled with fixed public ranges rather than with statistics of
    any client, so every state encodes its data in the same way. Needs the
    folktables package; the census files are downloaded to $CRYPTFED_DATA/acs."""
    try:
        from folktables import ACSDataSource, ACSIncome
    except ImportError:
        sys.exit("This example needs folktables: pip install folktables")
    source = ACSDataSource(survey_year=year, horizon='1-Year', survey='person', root_dir=str(DATA / 'acs'))
    # public upper bounds of each ACS code (age, class of worker, schooling, marital status,
    # occupation, place of birth, relationship, hours per week, sex, race)
    scale = np.array([99, 9, 24, 5, 9920, 555, 17, 99, 2, 9], dtype='float32')
    out = {}
    for s in states:
        x, y, _ = ACSIncome.df_to_numpy(source.get_data(states=[s], download=True))
        out[s] = ((x / scale).astype('float32'), y.astype('float32'), x[:, ACS_SEX].astype(int))
    return out


# ------------------------------------------------------------------ models
def _compile(model, lr=1e-3, loss='sparse_categorical_crossentropy'):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss=loss, metrics=['accuracy'])
    return model


def lenet5():
    """LeNet-5 (LeCun et al., 1998) for 28x28 inputs: 61,706 parameters."""
    tf.random.set_seed(SEED)
    L = tf.keras.layers
    return _compile(
        tf.keras.Sequential(
            [
                L.Input(shape=(28, 28, 1)),
                L.Conv2D(6, 5, padding='same', activation='relu'),
                L.AveragePooling2D(2),
                L.Conv2D(16, 5, activation='relu'),
                L.AveragePooling2D(2),
                L.Flatten(),
                L.Dense(120, activation='relu'),
                L.Dense(84, activation='relu'),
                L.Dense(10, activation='softmax'),
            ]
        )
    )


def small_cnn(input_shape=(28, 28, 1), classes=10):
    """14,410 parameters: one CKKS ciphertext at ring dimension 2^15."""
    tf.random.set_seed(SEED)
    L = tf.keras.layers
    return _compile(
        tf.keras.Sequential(
            [
                L.Input(shape=input_shape),
                L.Conv2D(8, 3, activation='relu'),
                L.MaxPooling2D(),
                L.Conv2D(16, 3, activation='relu'),
                L.MaxPooling2D(),
                L.Flatten(),
                L.Dense(32, activation='relu'),
                L.Dense(classes, activation='softmax'),
            ]
        )
    )


def cifar_cnn():
    """122,570 parameters (three convolutions, two dense layers)."""
    tf.random.set_seed(SEED)
    L = tf.keras.layers
    return _compile(
        tf.keras.Sequential(
            [
                L.Input(shape=(32, 32, 3)),
                L.Conv2D(32, 3, activation='relu'),
                L.MaxPooling2D(),
                L.Conv2D(64, 3, activation='relu'),
                L.MaxPooling2D(),
                L.Conv2D(64, 3, activation='relu'),
                L.Flatten(),
                L.Dense(64, activation='relu'),
                L.Dense(10, activation='softmax'),
            ]
        )
    )


def tabular_mlp(features=10):
    """Binary classifier for tabular data (913 parameters for 10 features)."""
    tf.random.set_seed(SEED)
    L = tf.keras.layers
    return _compile(
        tf.keras.Sequential(
            [
                L.Input(shape=(features,)),
                L.Dense(32, activation='relu'),
                L.Dense(16, activation='relu'),
                L.Dense(1, activation='sigmoid'),
            ]
        ),
        lr=3e-3,
        loss='binary_crossentropy',
    )


def sized_model(num_params, features=16):
    """A model with about num_params parameters (one hidden layer), to benchmark
    the cost of encryption against model size without the cost of training."""
    hidden = max(1, round((num_params - 1) / (features + 2)))
    tf.random.set_seed(SEED)
    L = tf.keras.layers
    return _compile(
        tf.keras.Sequential(
            [L.Input(shape=(features,)), L.Dense(hidden, activation='relu'), L.Dense(1, activation='sigmoid')]
        ),
        loss='binary_crossentropy',
    )


# ------------------------------------------------------------------ running
# Session options set from the command line (see parse_args)
SESSION_OPTIONS = {}


def parse_args(description, configs, default_rounds):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('configs', nargs='*', help=f"configurations to run (default: all). One of: {', '.join(configs)}")
    p.add_argument('--rounds', type=int, default=default_rounds)
    p.add_argument('--quick', action='store_true', help='a tiny run, to check that everything works')
    p.add_argument('--out', type=Path, default=None, help=f'results directory (default {RESULTS}/<example>)')
    p.add_argument('--list', action='store_true', help='print the configurations and exit')
    p.add_argument(
        '--client-workers',
        type=int,
        default=1,
        help='worker processes training the clients in parallel (CrypTFed client_workers)',
    )
    p.add_argument(
        '--fhe-device',
        default='cpu',
        help="'gpu' or 'gpu:<index>' evaluates compiled CKKS aggregations on a GPU (CrypTFed fhe_device, "
        "docs/gpu.md); other configurations stay on the CPU",
    )
    args = p.parse_args()
    SESSION_OPTIONS['client_workers'] = args.client_workers
    SESSION_OPTIONS['fhe_device'] = args.fhe_device
    if args.list:
        print('\n'.join(configs))
        sys.exit(0)
    unknown = [c for c in args.configs if c not in configs]
    if unknown:
        p.error(f"unknown configuration(s) {unknown}; use --list")
    args.configs = args.configs or list(configs)
    if args.quick:
        args.rounds = min(args.rounds, 2)
    return args


def _runs_on_gpu(kwargs):
    """Whether a session can use fhe_device: a compiled aggregation under CKKS."""
    compiled = 'custom_aggregation' in kwargs or kwargs.get('aggregator_name', 'auto') in (
        'auto',
        'fedavg',
        'ckks_fedavg',
        'fedavgm',
    )
    return kwargs.get('use_fhe', True) and 'ckks' in kwargs.get('fhe_scheme', 'ckks') and compiled


def run_session(out_dir, name, model_fn, clients, test_data, rounds, extra=None, **cryptfed_kwargs):
    """Run one federated session and write <out_dir>/<name>.json, plus the
    benchmark log as <name>.csv, <name>_summary.csv and <name>_rounds.csv.
    Returns (summary, final model)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything()
    start = time.time()
    cryptfed_kwargs.setdefault('seed', SEED)  # client sampling
    for key, value in SESSION_OPTIONS.items():
        if key == 'fhe_device' and not _runs_on_gpu(cryptfed_kwargs):
            continue
        cryptfed_kwargs.setdefault(key, value)
    orchestrator = CrypTFed(
        model_fn=model_fn, clients=clients, test_data=test_data, num_rounds=rounds, **cryptfed_kwargs
    )
    model = orchestrator.run()
    wall = time.time() - start
    bm = orchestrator.server.benchmark_manager
    bm.export_all(out_dir / f'{name}.csv')  # events, _summary and _rounds CSVs
    means = bm.summarize().set_index('metric')['mean']
    per_round = bm.per_round()

    def mean_of(metric):
        return float(means[metric]) if metric in means else None

    accuracy = (
        per_round.loc[per_round['round'] > 0, 'Model Accuracy'].dropna().tolist()
        if 'Model Accuracy' in per_round
        else None
    )
    summary = {
        'name': name,
        'rounds': rounds,
        'num_clients': len(clients),
        'model_size': int(sum(w.size for w in model.get_weights())),
        'accuracy_per_round': accuracy,
        'final_accuracy': accuracy[-1] if accuracy else None,
        'key_generation_s': mean_of('Key Generation Time'),
        'encryption_s_per_client': mean_of('Encryption Time'),
        'decryption_s': mean_of('Decryption Time'),
        'aggregation_s_per_round': mean_of('Round Aggregation Time'),
        'round_s': mean_of('Round Time'),
        'train_s_per_client': mean_of('Local Train Time'),
        'upload_bytes_per_client': mean_of('Network Transfer Size'),
        'compile_s': mean_of('Aggregation Compile Time'),
        'wall_s': wall,
        'settings': {
            k: v if isinstance(v, (str, int, float, bool, type(None))) else getattr(v, '__name__', str(v))
            for k, v in cryptfed_kwargs.items()
        },
    }
    manager = getattr(orchestrator.server, 'fhe_manager', None)
    if manager is not None and getattr(manager, 'cc', None) is not None:
        summary['ring_dim'] = int(manager.cc.GetRingDimension())
    program = getattr(orchestrator.server.aggregator, 'last_program', None)
    if program is not None:
        summary['compiled'] = {
            'pipeline': program.pipeline,
            'depth': program.depth,
            'context_depth': program.context_depth,
            'traced_depth': program.traced_depth,
            'ring_dim': program.ring_dim,
            'counts': dict(program.counts),
        }
    summary.update(extra or {})
    (out_dir / f'{name}.json').write_text(json.dumps(summary, indent=1))
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k
                in (
                    'name',
                    'final_accuracy',
                    'aggregation_s_per_round',
                    'upload_bytes_per_client',
                    'ring_dim',
                    'wall_s',
                )
            }
        ),
        flush=True,
    )
    return summary, model


def evaluate_per_client(model, datasets):
    """Accuracy of `model` on each client's own held-out data: {client: accuracy}."""
    return {name: float(model.evaluate(x, y, verbose=0)[1]) for name, (x, y) in datasets.items()}
