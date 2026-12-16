"""PyTorch models (cryptfed.models.TorchModel and bare torch.nn.Module)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from conftest import make_data  # noqa: E402
from cryptfed import CrypTFed, TorchModel, as_model  # noqa: E402
from cryptfed.core.federated_client import FederatedClient  # noqa: E402


def torch_mlp():
    """Module-level, so that worker processes can import it."""
    return nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 3))


def torch_bn():
    return nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))


def torch_sgd():
    return TorchModel(torch_mlp(), optimizer='sgd')


def _flat(weights):
    return np.concatenate([np.asarray(w).ravel() for w in weights])


def _clients(n, model_fn=torch_mlp, **kwargs):
    return [
        FederatedClient(f"client_{i}", model_fn, *make_data(64, seed=i), local_epochs=1, deterministic_seed=i, **kwargs)
        for i in range(n)
    ]


# ------------------------------------------------------------------ adapter
def test_weights_are_the_float_state_in_order():
    net = as_model(torch_bn())
    names = [k for k, v in net.module.state_dict().items() if v.is_floating_point()]
    assert 'num_batches_tracked' not in ' '.join(names)  # integer buffers stay local
    assert any('running_mean' in k for k in names)  # float buffers are aggregated
    weights = net.get_weights()
    assert [w.shape for w in weights] == [tuple(net.module.state_dict()[k].shape) for k in names]
    new = [np.full(w.shape, i, dtype=np.float64) for i, w in enumerate(weights)]
    net.set_weights(new)
    for w, got in zip(new, net.get_weights()):
        np.testing.assert_array_equal(got, w.astype(np.float32))
    with pytest.raises(ValueError, match="shape"):
        net.set_weights([np.zeros(3)] + new[1:])
    with pytest.raises(ValueError, match="weight arrays"):
        net.set_weights(new[:-1])


def test_as_model_dispatch():
    module = torch_mlp()
    assert as_model(module).original is module  # a bare module is handed back as is
    wrapped = TorchModel(torch_mlp())
    assert as_model(wrapped) is wrapped and wrapped.original is wrapped
    with pytest.raises(TypeError, match="model_fn returned"):
        as_model(object())
    with pytest.raises(ValueError, match="optimizer"):
        TorchModel(torch_mlp(), optimizer='rmsprop')


def test_keras_on_the_torch_backend_stays_a_keras_model():
    keras = pytest.importorskip("keras")
    from conftest import make_model
    from cryptfed.models import KerasModel

    model = make_model()
    if keras.backend.backend() != 'torch':
        pytest.skip("only relevant on the PyTorch backend, where Keras models are torch modules")
    assert isinstance(as_model(model), KerasModel)


def test_training_learns_and_is_reproducible():
    x, y = make_data(512, seed=0)
    results = []
    for _ in range(2):
        torch.manual_seed(0)
        net = as_model(torch_mlp())
        before = net.evaluate(x, y)
        net.fit(x, y, epochs=5, batch_size=32, learning_rate=0.01)
        results.append((before, net.evaluate(x, y), _flat(net.get_weights())))
    (before, after, w1), (_, _, w2) = results
    assert after[0] < before[0] and after[1] > 0.8
    np.testing.assert_array_equal(w1, w2)


def test_gradient_ascent_increases_the_loss():
    x, y = make_data(256, seed=0)
    torch.manual_seed(0)
    net = as_model(torch_mlp())
    loss = net.evaluate(x, y)[0]
    net.fit(x, y, epochs=3, batch_size=32, learning_rate=0.01, ascent=True)
    assert net.evaluate(x, y)[0] > loss


def test_proximal_term_keeps_the_model_close_to_global():
    x, y = make_data(256, seed=0)

    def distance(mu):
        torch.manual_seed(0)
        net = as_model(torch_mlp())
        start = net.get_weights()
        net.fit(x, y, epochs=3, batch_size=32, learning_rate=0.05, proximal_mu=mu, global_weights=start)
        return np.linalg.norm(_flat(net.get_weights()) - _flat(start))

    assert distance(10.0) < 0.6 * distance(0.0)


def test_binary_logit_column_and_custom_loss():
    x, y = make_data(256, num_classes=2, seed=0)
    torch.manual_seed(0)
    net = TorchModel(nn.Sequential(nn.Linear(8, 1)), loss=nn.BCEWithLogitsLoss(), optimizer='sgd')
    net.fit(x, y, epochs=20, batch_size=32, learning_rate=0.1)
    loss, accuracy = net.evaluate(x, y)
    assert accuracy > 0.9
    assert net.predict(x).shape == (256, 1)


# ------------------------------------------------------------------ sessions
def test_plaintext_session_returns_the_users_module(test_data):
    clients = _clients(3)
    orchestrator = CrypTFed(torch_mlp, clients, test_data, use_fhe=False, num_rounds=2, seed=0)
    model = orchestrator.run()
    assert isinstance(model, nn.Sequential)
    # The model after the last aggregation: the clients' average.
    expected = np.average([_flat(c.net.get_weights()) for c in clients], axis=0, weights=[c.weight for c in clients])
    np.testing.assert_allclose(_flat(as_model(model).get_weights()), expected, atol=1e-6)
    np.testing.assert_allclose(
        _flat(as_model(model).get_weights()), _flat(orchestrator.server.get_encrypted_global_model())
    )


@pytest.mark.fhe
@pytest.mark.parametrize(
    "scheme,setting", [("ckks", "single_key"), ("threshold_ckks", "threshold"), ("bfv", "single_key")]
)
def test_encrypted_fedavg_averages_the_torch_clients(test_data, scheme, setting):
    clients = _clients(3)
    model = CrypTFed(
        torch_mlp,
        clients,
        test_data,
        use_fhe=True,
        fhe_scheme=scheme,
        crypto_setting=setting,
        threshold_parties=2,
        num_rounds=1,
        seed=0,
    ).run()
    expected = np.average([_flat(c.net.get_weights()) for c in clients], axis=0, weights=[c.weight for c in clients])
    atol = 1e-4 if 'ckks' in scheme else 1e-3  # BFV: fixed-point weights
    np.testing.assert_allclose(_flat(as_model(model).get_weights()), expected, atol=atol)


def test_torch_model_with_options_and_attacks(test_data):
    clients = _clients(4, model_fn=torch_sgd, local_lr=0.05)
    clients[0].byzantine, clients[0].attack_type = True, 'gradient_ascent'
    clients[1].byzantine, clients[1].attack_type = True, 'label_shuffling'
    clients[2].proximal_mu = 0.1
    model = CrypTFed(torch_sgd, clients, test_data, use_fhe=False, num_rounds=2, seed=0).run()
    assert isinstance(model, TorchModel)


def test_parallel_training_matches_sequential_with_torch(test_data):
    def run(workers):
        torch.manual_seed(0)
        return CrypTFed(
            torch_mlp, _clients(4), test_data, use_fhe=False, num_rounds=2, seed=0, client_workers=workers
        ).run()

    sequential, parallel = run(1), run(2)
    np.testing.assert_allclose(
        _flat(as_model(parallel).get_weights()), _flat(as_model(sequential).get_weights()), atol=1e-5
    )


def test_payload_metrics_use_the_torch_model(test_data):
    from cryptfed.compiler import aggregation

    @aggregation(metrics={'local_accuracy': 'plain'})
    def accuracy_weighted(r):
        total = sum(c['local_accuracy'] for c in r.clients)
        return sum(c['local_accuracy'] / total * c.model for c in r.clients)

    clients = _clients(3, use_payload_mode=True, validation_data=test_data)
    model = CrypTFed(
        torch_mlp, clients, test_data, use_fhe=False, num_rounds=1, seed=0, custom_aggregation=accuracy_weighted
    ).run()
    assert isinstance(model, nn.Sequential)
