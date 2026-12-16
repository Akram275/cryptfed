"""Keras and PyTorch models behind one interface.

CrypTFed needs few things from a model: its weights as a list of NumPy
arrays (which clients encrypt and the server aggregates), local training on
NumPy data, and evaluation. `as_model` wraps whatever `model_fn` returns:

- a compiled Keras model (tf.keras, or Keras 3 on any backend), used as is;
- a `torch.nn.Module`, trained with cross-entropy and Adam;
- a `TorchModel`, which wraps a module with another loss, optimizer or device.

Everything else in CrypTFed (the FHE schemes, the compiler, the aggregators)
only sees flat weight vectors and does not depend on the framework. Where
CrypTFed hands a model back to user code (custom metrics, the model `run()`
returns), it hands back the object `model_fn` returned.
"""

from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np


class ModelAdapter:
    """What CrypTFed calls on a model. `original` is the object model_fn returned."""

    original: Any

    def get_weights(self) -> List[np.ndarray]:
        raise NotImplementedError

    def set_weights(self, weights: Sequence[np.ndarray]) -> None:
        raise NotImplementedError

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        proximal_mu: float = 0.0,
        global_weights: Optional[Sequence[np.ndarray]] = None,
        ascent: bool = False,
        verbose: int = 0,
    ) -> None:
        """Local training: `epochs` passes over (x, y) in shuffled batches of
        `batch_size`, dropping the last incomplete batch.

        proximal_mu > 0 applies FedProx's proximal step towards
        global_weights after every optimizer step: w <- (w + eta mu w_global) /
        (1 + eta mu), with eta the learning rate. ascent=True maximises the
        loss instead (the gradient ascent attack).
        """
        raise NotImplementedError

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """(loss, metric) on (x, y). The metric is the model's first metric
        (accuracy for classifiers), 0 if it has none."""
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def seed(self, seed: int) -> None:
        """Seed the framework's random state (initialisation, shuffling, dropout)."""


# ------------------------------------------------------------------ Keras
class KerasModel(ModelAdapter):
    """A compiled Keras model (tf.keras or Keras 3).

    The model must be compiled with an optimizer, a loss and, for accuracy to
    be reported, metrics=['accuracy'].
    """

    def __init__(self, model: Any):
        self.model = model
        self.original = model

    def get_weights(self) -> List[np.ndarray]:
        return self.model.get_weights()

    def set_weights(self, weights: Sequence[np.ndarray]) -> None:
        self.model.set_weights(list(weights))

    def _proximal_callback(self, global_weights: Sequence[np.ndarray], factor: float) -> Any:
        """Keras callback applying the proximal step after every batch. It
        only uses the callback API, so it works with tf.keras and Keras 3."""
        import importlib

        keras_module = importlib.import_module(type(self.model).__module__.split('.')[0])
        base = keras_module.callbacks.Callback
        # Global values of the trainable variables, matched by position in
        # model.weights (get_weights() follows the same order).
        trainable_ids = {id(v) for v in self.model.trainable_weights}
        targets = [(v, np.asarray(g)) for v, g in zip(self.model.weights, global_weights) if id(v) in trainable_ids]

        class _Proximal(base):  # type: ignore[valid-type,misc]  # the Keras backend's Callback
            def on_train_batch_end(self, batch, logs=None):
                for variable, global_value in targets:
                    variable.assign((variable.numpy() + factor * global_value) / (1.0 + factor))

        return _Proximal()

    def fit(
        self,
        x,
        y,
        *,
        epochs,
        batch_size,
        learning_rate,
        proximal_mu=0.0,
        global_weights=None,
        ascent=False,
        verbose=0,
    ):
        optimizer = self.model.optimizer
        original_lr = optimizer.learning_rate.numpy()
        # Gradient ascent: a negative learning rate.
        optimizer.learning_rate.assign(-abs(learning_rate) if ascent else learning_rate)
        callbacks = []
        if proximal_mu > 0:
            if global_weights is None:
                raise ValueError("The proximal step needs the global weights.")
            callbacks.append(self._proximal_callback(global_weights, learning_rate * proximal_mu))
        try:
            self.model.fit(
                x,
                y,
                epochs=epochs,
                batch_size=batch_size,
                steps_per_epoch=len(x) // batch_size,
                shuffle=True,
                verbose=verbose,
                callbacks=callbacks,
            )
        finally:
            optimizer.learning_rate.assign(original_lr)

    def evaluate(self, x, y):
        result = self.model.evaluate(x, y, verbose=0)
        if isinstance(result, (list, tuple)):
            return float(result[0]), float(result[1]) if len(result) > 1 else 0.0
        return float(result), 0.0

    def predict(self, x):
        return np.asarray(self.model.predict(x, verbose=0))

    def seed(self, seed):
        # TensorFlow is imported here rather than at module level so that the
        # FHE and aggregation code can be used without it.
        try:
            import tensorflow as tf
        except ImportError:
            tf = None
        if tf is not None:
            tf.random.set_seed(seed)
            try:
                tf.config.experimental.enable_op_determinism()
            except (AttributeError, RuntimeError):
                import os

                os.environ['TF_DETERMINISTIC_OPS'] = '1'
        else:
            try:
                import keras

                keras.utils.set_random_seed(seed)
            except ImportError:
                pass


# ------------------------------------------------------------------ PyTorch
def _is_torch_module(obj: Any) -> bool:
    return any(c.__module__ == 'torch.nn.modules.module' and c.__name__ == 'Module' for c in type(obj).__mro__)


def _is_keras_model(obj: Any) -> bool:
    # Checked before torch: on the PyTorch backend, Keras 3 models are also torch modules.
    return all(hasattr(obj, a) for a in ('fit', 'evaluate', 'get_weights', 'set_weights', 'compile'))


class TorchModel(ModelAdapter):
    """A `torch.nn.Module` with what local training needs.

    Args:
        module: The network. Its outputs are logits for classification.
        loss: f(outputs, targets) -> scalar tensor (default: cross-entropy,
            for integer class labels).
        optimizer: 'adam', 'sgd', or f(parameters, lr) -> torch.optim.Optimizer.
            It is created at the first local training and kept from round to
            round, like a Keras model's optimizer.
        device: Where to train and evaluate ('cpu', 'cuda', ...).
        eval_batch_size: Batch size of evaluate() and predict().

    The weights CrypTFed aggregates are the floating-point entries of the
    module's state_dict, in its order: the parameters and float buffers such
    as batch-norm statistics. Integer buffers (batch-norm's batch counter)
    stay local. Inputs and labels arrive as NumPy arrays: floating-point
    arrays become float32 tensors and integer arrays int64 tensors. Classifier
    accuracy is the argmax of the outputs against integer labels, or for a
    single output column, the sign of the logit against 0/1 labels.
    """

    def __init__(
        self,
        module: Any,
        loss: Optional[Callable] = None,
        optimizer: Union[str, Callable] = 'adam',
        device: str = 'cpu',
        eval_batch_size: int = 256,
    ):
        import torch

        if not _is_torch_module(module):
            raise TypeError(f"TorchModel wraps a torch.nn.Module, not {type(module).__name__}.")
        self.module = module.to(device)
        self.loss = loss if loss is not None else torch.nn.CrossEntropyLoss()
        if isinstance(optimizer, str) and optimizer not in ('adam', 'sgd'):
            raise ValueError("optimizer must be 'adam', 'sgd' or a function (parameters, lr) -> optimizer.")
        self.optimizer_spec = optimizer
        self.optimizer: Any = None
        self.device = device
        self.eval_batch_size = eval_batch_size
        self.original = self
        self._names = [k for k, v in self.module.state_dict().items() if v.is_floating_point()]

    # -- weights
    def get_weights(self):
        state = self.module.state_dict()
        return [state[k].detach().cpu().numpy().copy() for k in self._names]

    def set_weights(self, weights):
        import torch

        if len(weights) != len(self._names):
            raise ValueError(f"Expected {len(self._names)} weight arrays, got {len(weights)}.")
        state = self.module.state_dict()
        with torch.no_grad():
            for k, w in zip(self._names, weights):
                if tuple(state[k].shape) != tuple(np.shape(w)):
                    raise ValueError(f"Weight {k} has shape {tuple(state[k].shape)}, got {tuple(np.shape(w))}.")
                state[k].copy_(torch.as_tensor(np.asarray(w)))

    # -- data
    def _tensor(self, a: np.ndarray) -> Any:
        import torch

        a = np.asarray(a)
        dtype = torch.float32 if np.issubdtype(a.dtype, np.floating) else torch.int64
        return torch.as_tensor(a, dtype=dtype, device=self.device)

    def _make_optimizer(self, learning_rate: float) -> Any:
        import torch

        params = self.module.parameters()
        if self.optimizer_spec == 'adam':
            return torch.optim.Adam(params, lr=learning_rate)
        if self.optimizer_spec == 'sgd':
            return torch.optim.SGD(params, lr=learning_rate)
        make = self.optimizer_spec
        assert callable(make)
        return make(params, learning_rate)

    # -- training
    def fit(
        self,
        x,
        y,
        *,
        epochs,
        batch_size,
        learning_rate,
        proximal_mu=0.0,
        global_weights=None,
        ascent=False,
        verbose=0,
    ):
        import torch

        if self.optimizer is None:
            self.optimizer = self._make_optimizer(learning_rate)
        for group in self.optimizer.param_groups:
            group['lr'] = learning_rate
        prox: List[Tuple[Any, Any]] = []
        factor = learning_rate * proximal_mu
        if proximal_mu > 0:
            if global_weights is None:
                raise ValueError("The proximal step needs the global weights.")
            by_name = dict(zip(self._names, global_weights))
            prox = [
                (p, self._tensor(np.asarray(by_name[n], dtype=np.float32)))
                for n, p in self.module.named_parameters()
                if p.requires_grad
            ]
        self.module.train()
        steps = len(x) // batch_size
        for epoch in range(epochs):
            order = torch.randperm(len(x)).numpy()
            total = 0.0
            for s in range(steps):
                idx = order[s * batch_size : (s + 1) * batch_size]
                outputs = self.module(self._tensor(x[idx]))
                loss = self.loss(outputs, self._target(y[idx], outputs))
                self.optimizer.zero_grad()
                (-loss if ascent else loss).backward()
                self.optimizer.step()
                if prox:
                    with torch.no_grad():
                        for p, g in prox:
                            p.add_(g, alpha=factor).div_(1.0 + factor)
                total += float(loss.detach())
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}: loss {total / max(steps, 1):.4f}")

    def _target(self, y: np.ndarray, outputs: Any) -> Any:
        t = self._tensor(y)
        # A single output column with 0/1 labels (BCEWithLogitsLoss) wants float targets of the same shape.
        if outputs.ndim == 2 and outputs.shape[1] == 1 and t.ndim == 1:
            t = t.float().unsqueeze(1)
        return t

    # -- evaluation
    def predict(self, x):
        import torch

        self.module.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x), self.eval_batch_size):
                out.append(self.module(self._tensor(x[i : i + self.eval_batch_size])).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0,))

    def evaluate(self, x, y):
        import torch

        self.module.eval()
        loss_sum, correct, n = 0.0, 0, len(x)
        with torch.no_grad():
            for i in range(0, n, self.eval_batch_size):
                xb, yb = x[i : i + self.eval_batch_size], np.asarray(y[i : i + self.eval_batch_size])
                outputs = self.module(self._tensor(xb))
                loss_sum += float(self.loss(outputs, self._target(yb, outputs))) * len(xb)
                o = outputs.cpu().numpy()
                if o.ndim == 2 and o.shape[1] > 1:
                    pred = o.argmax(axis=1)
                else:
                    pred = (o.reshape(len(xb)) > 0).astype(np.int64)
                correct += int(np.sum(pred == yb.reshape(len(xb))))
        return loss_sum / max(n, 1), correct / max(n, 1)

    def seed(self, seed):
        import torch

        torch.manual_seed(seed)


def as_model(obj: Any) -> ModelAdapter:
    """Wrap what model_fn returned: a compiled Keras model, a torch.nn.Module
    (cross-entropy and Adam) or a TorchModel / other ModelAdapter (as is)."""
    if isinstance(obj, ModelAdapter):
        return obj
    if _is_keras_model(obj):
        return KerasModel(obj)
    if _is_torch_module(obj):
        adapter = TorchModel(obj)
        adapter.original = obj
        return adapter
    raise TypeError(
        f"model_fn returned a {type(obj).__name__}: expected a compiled Keras model, "
        "a torch.nn.Module or a cryptfed.TorchModel."
    )
