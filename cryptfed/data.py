"""Splitting a dataset across federated clients.

Each split function returns one array of sample indices per client, so the
same split can index features, labels and any side information (for example a
sensitive attribute). make_clients turns a split into FederatedClient objects.

    parts = dirichlet_split(y_train, num_clients=20, alpha=0.5, seed=0)
    clients = make_clients(x_train, y_train, parts, model_fn, local_epochs=1)
"""

from typing import Callable, Dict, Hashable, List, Sequence, Optional

import numpy as np

#: FederatedClient trains on whole batches of 32 samples, so a client needs at least that many.
MIN_CLIENT_SAMPLES = 32


def iid_split(num_samples: int, num_clients: int, seed: int = 0) -> List[np.ndarray]:
    """Shuffle the samples and deal them out in equal shares."""
    if not 1 <= num_clients <= num_samples:
        raise ValueError(f"cannot split {num_samples} samples across {num_clients} clients")
    order = np.random.default_rng(seed).permutation(num_samples)
    return [np.sort(p) for p in np.array_split(order, num_clients)]


def dirichlet_split(
    labels: Sequence,
    num_clients: int,
    alpha: float,
    seed: int = 0,
    min_size: int = MIN_CLIENT_SAMPLES,
    max_tries: int = 100,
) -> List[np.ndarray]:
    """Label-skewed split (Hsu et al., 2019): for every class, the share of its
    samples that goes to each client is drawn from Dirichlet(alpha). Small
    alpha (0.1) gives clients that hold one or two classes, large alpha (100)
    is close to IID. The draw is repeated until every client has at least
    min_size samples."""
    labels = np.asarray(labels).ravel()
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if num_clients * min_size > len(labels):
        raise ValueError(f"{len(labels)} samples cannot give {num_clients} clients {min_size} samples each")
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    for _ in range(max_tries):
        parts: List[list] = [[] for _ in range(num_clients)]
        for c in classes:
            idx = rng.permutation(np.flatnonzero(labels == c))
            shares = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(shares)[:-1] * len(idx)).astype(int)
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p, dtype=int)) for p in parts]
    raise ValueError(
        f"no Dirichlet({alpha}) split gave every client {min_size} samples in {max_tries} "
        f"tries: use fewer clients, a larger alpha or a smaller min_size"
    )


def group_split(groups: Sequence[Hashable], order: Optional[Sequence[Hashable]] = None) -> Dict[Hashable, np.ndarray]:
    """Natural split: one client per value of `groups` (a hospital, a region,
    a writer...). Returns {group: indices}, in the order given or sorted."""
    groups = np.asarray(groups)
    keys = list(order) if order is not None else sorted(np.unique(groups).tolist())
    return {k: np.flatnonzero(groups == k) for k in keys}


def label_distribution(labels: Sequence, parts: Sequence[np.ndarray]) -> np.ndarray:
    """(clients x classes) matrix of label proportions, to report how skewed a split is."""
    labels = np.asarray(labels).ravel()
    classes = np.unique(labels)
    out = np.zeros((len(parts), len(classes)))
    for k, p in enumerate(parts):
        counts = np.array([(labels[p] == c).sum() for c in classes], dtype=float)
        out[k] = counts / max(counts.sum(), 1)
    return out


def make_clients(x, y, parts, model_fn: Callable, prefix: str = 'client', **client_kwargs) -> list:
    """One FederatedClient per index array in `parts` (a list, or a dict whose
    keys name the clients). Extra keyword arguments go to every FederatedClient;
    pass a callable `per_client(name, idx) -> dict` to give clients different
    arguments (attacks, validation data...)."""
    from .core.federated_client import FederatedClient

    per_client = client_kwargs.pop('per_client', None)
    items = parts.items() if isinstance(parts, dict) else ((f'{prefix}_{k}', p) for k, p in enumerate(parts))
    clients = []
    for name, idx in items:
        idx = np.asarray(idx, dtype=int)
        if len(idx) < MIN_CLIENT_SAMPLES:
            raise ValueError(f"{name} has {len(idx)} samples, fewer than one batch of {MIN_CLIENT_SAMPLES}")
        kwargs = dict(client_kwargs)
        if per_client is not None:
            kwargs.update(per_client(name, idx) or {})
        clients.append(FederatedClient(str(name), model_fn, x[idx], y[idx], **kwargs))
    return clients
