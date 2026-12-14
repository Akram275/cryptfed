"""Local training of the clients in worker processes.

The simulation runs every client in one process. Keras holds the GIL for
much of each training step, so threads do not train clients faster, but
processes do: each worker trains its clients with a share of the CPU
threads. Encryption, the attacks on updates, the metrics and the protocol
stay in the main process, so workers never hold key material.

Each client is pinned to one worker, which keeps the client's model, and
therefore its optimizer state, from round to round, as the client itself
does in a sequential session.
"""

import logging
import multiprocessing as mp
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# In a worker: client_id -> training replica (see FederatedClient.training_replica)
_REPLICAS: Dict[Any, Any] = {}


def _init_worker(threads: int, payload: bytes) -> None:
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(threads)
    try:
        import torch

        torch.set_num_threads(threads)
    except ImportError:
        pass
    try:
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except (ImportError, RuntimeError, AttributeError):
        pass
    for replica in pickle.loads(payload):
        _REPLICAS[replica.client_id] = replica


def _train(client_id: Any, global_weights: List[np.ndarray]) -> Tuple[List[np.ndarray], float]:
    return _REPLICAS[client_id].train_locally(global_weights)


class ClientPool:
    """Worker processes that run FederatedClient.train_locally.

    workers: number of processes. threads_per_worker: CPU threads each uses
    for training (default: OMP_NUM_THREADS, or the CPU count, divided by
    workers).
    """

    def __init__(self, clients: List[Any], workers: int, threads_per_worker: int = 0):
        if workers < 2:
            raise ValueError("A ClientPool needs at least 2 workers.")
        total = int(os.environ.get('OMP_NUM_THREADS') or os.cpu_count() or 1)
        threads = threads_per_worker or max(1, total // workers)
        groups: List[List[Any]] = [[] for _ in range(workers)]
        self._worker_of: Dict[Any, int] = {}
        for i, client in enumerate(clients):
            groups[i % workers].append(client.training_replica())
            self._worker_of[client.client_id] = i % workers
        context = mp.get_context('spawn')
        self._executors = []
        for group in groups:
            try:
                payload = pickle.dumps(group)
            except (pickle.PicklingError, AttributeError, TypeError) as e:
                self.close()
                raise ValueError(
                    "client_workers > 1 sends each client's model_fn and data to a worker process, so model_fn "
                    f"must be a module-level function that pickle can import ({e})."
                ) from e
            self._executors.append(
                ProcessPoolExecutor(1, mp_context=context, initializer=_init_worker, initargs=(threads, payload))
            )
        logger.info(f"Training {len(clients)} clients in {workers} worker processes, {threads} threads each.")

    def train(self, clients: List[Any], global_weights: List[np.ndarray]) -> Dict[Any, Tuple[List[np.ndarray], float]]:
        """Train the given clients from global_weights. Returns client_id -> (weights, seconds)."""
        futures = {
            c.client_id: self._executors[self._worker_of[c.client_id]].submit(_train, c.client_id, global_weights)
            for c in clients
        }
        return {client_id: future.result() for client_id, future in futures.items()}

    def close(self) -> None:
        for executor in getattr(self, '_executors', []):
            executor.shutdown(wait=True, cancel_futures=True)
        self._executors = []

    def __enter__(self) -> 'ClientPool':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
