"""Quickstart: encrypted federated learning in 30 lines.

Ten clients train a small CNN on MNIST and send their models encrypted under
CKKS. The server averages the ciphertexts without decrypting them, and only
the aggregate is decrypted.

    python examples/quickstart.py
"""
from _shared import load_image_dataset, small_cnn

from cryptfed import CrypTFed
from cryptfed.data import iid_split, make_clients

(x, y), (x_test, y_test) = load_image_dataset('mnist')
parts = iid_split(len(x), num_clients=10, seed=0)
clients = make_clients(x, y, parts, small_cnn, local_epochs=1)

orchestrator = CrypTFed(
    model_fn=small_cnn,
    clients=clients,
    test_data=(x_test, y_test),
    use_fhe=True,
    fhe_scheme='ckks',           # or 'bfv', 'bgv', 'threshold_ckks', ...
    crypto_setting='single_key',  # or 'threshold' (no party holds the whole secret key)
    num_rounds=3,
)
model = orchestrator.run()
print('test accuracy:', model.evaluate(x_test, y_test, verbose=0)[1])
orchestrator.server.benchmark_manager.export_to_csv('quickstart_costs.csv')   # cost of every phase
