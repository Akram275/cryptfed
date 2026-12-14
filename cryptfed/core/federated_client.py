"""A federated client: local training, encryption, and key-holder duties.

Clients train on their own data, encrypt their update and send it to the
server. Some clients also hold key material: in single-key mode every client
holds the shared key pair, in threshold mode the key holders hold shares
of the joint key and take part in decryptions and refreshes.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import time
import openfhe
import openfhe_numpy as onp
import logging
import random
import os
import zlib

from .protocol_state import ClientStateMachine, ClientState

ATTACK_TYPES = ('sign_flipping', 'random_noise', 'gradient_ascent', 'label_shuffling')


class FederatedClient:
    """A client of the federation, optionally Byzantine.

    Args:
        client_id: Unique name of the client (used in logs and benchmarks).
        model_fn: Builds a fresh compiled Keras model.
        x_train, y_train: Local training data, truncated to a multiple of the
            batch size (32). The number of samples kept is the client's
            aggregation weight.
        local_epochs: Local epochs per round.
        local_lr: Learning rate of the local optimiser.
        verbose: Keras verbosity during local training.
        chunking_strategy: Only 'flatten' (one shared chunk layout).
        byzantine: Makes the client run attack_type every round.
        attack_type: 'sign_flipping', 'random_noise' (attack_args: scale),
            'gradient_ascent' or 'label_shuffling'.
        attack_args: Parameters of the attack.
        deterministic_seed: Seeds the local training for reproducibility.
        use_payload_mode: Send a payload (model update plus statistics, see
            core/payload.py) instead of a bare update; needed by custom
            aggregation rules that read client metrics.
        validation_data: (x_val, y_val) used for the payload's local metrics.
        custom_metrics_fn: f(model, validation_data, previous_weights=...) ->
            dict of extra payload metrics.
        proximal_mu: FedProx coefficient of (mu/2) ||w - w_global||^2
            (0 disables it; FedProx sets it for every client).
    """

    def __init__(
        self,
        client_id: str,
        model_fn: Callable,
        x_train: np.ndarray,
        y_train: np.ndarray,
        local_epochs: int,
        local_lr: float = 0.001,
        verbose: int = 0,
        chunking_strategy: str = 'flatten',
        byzantine: bool = False,
        attack_type: Optional[str] = None,
        attack_args: Optional[Dict] = None,
        deterministic_seed: Optional[int] = None,
        use_payload_mode: bool = False,
        validation_data: Optional[Tuple] = None,
        custom_metrics_fn: Optional[Callable] = None,
        proximal_mu: float = 0.0,
    ):
        self.client_id = client_id
        self.deterministic_seed = deterministic_seed
        # The attacks draw from their own generator, so that they neither
        # depend on nor disturb the global numpy state.
        if deterministic_seed is None:
            self._rng = np.random.default_rng()
        else:
            self._rng = np.random.default_rng([deterministic_seed, zlib.crc32(str(client_id).encode())])

        # Ensure the dataset size is divisible by the batch size to prevent warnings.
        batch_size = 32
        num_samples = len(x_train)
        samples_to_keep = (num_samples // batch_size) * batch_size
        self.x_train = x_train[:samples_to_keep]
        self.y_train = y_train[:samples_to_keep]

        self.weight = len(self.x_train)
        self.model_fn = model_fn
        self.model = model_fn()
        self.local_epochs = local_epochs
        self.local_lr = local_lr
        self.verbose = verbose
        if chunking_strategy != 'flatten':
            # Ciphertexts are aggregated index by index and decrypted with one
            # shared layout (see BaseFHEManager.split_vector), so every client
            # must use the same chunking. 'per_layer' produced a layout that the
            # server and the decryptors could not reconstruct.
            raise ValueError(f"Unsupported chunking_strategy '{chunking_strategy}'; only 'flatten' is supported.")
        self.chunking_strategy = chunking_strategy
        self.encryption_service: Any = None  # the session's FHE manager (public view or keyed)
        if byzantine and attack_type not in ATTACK_TYPES:
            # A misspelt attack used to leave the "Byzantine" client honest.
            raise ValueError(
                f"Unknown attack_type {attack_type!r} for a byzantine client; " f"choose one of {ATTACK_TYPES}."
            )
        self.byzantine = byzantine
        self.attack_type = attack_type
        self.attack_args = attack_args or {}

        # Modular payload support (optional)
        self.use_payload_mode = use_payload_mode
        self.validation_data = validation_data
        self.custom_metrics_fn = custom_metrics_fn
        self._payload_config: Dict[str, Dict[str, Any]] = {}
        self._prev_global_weights = None

        # FedProx proximal term (mu/2) ||w - w_global||^2; 0 disables it.
        if proximal_mu < 0:
            raise ValueError("proximal_mu must be non-negative.")
        self.proximal_mu = proximal_mu

        # State machine (will be set by orchestrator if enabled)
        self.state_machine: Optional[ClientStateMachine] = None

        # State for Threshold Cryptography: the key shares this client holds,
        # by share index (one share per key holder with an n-of-n threshold,
        # several replicated ones with t < n, see core/threshold_channel.py).
        self.key_shares: Dict[int, Any] = {}
        # Shamir t-of-n (core/shamir.py): this key holder's evaluation point and
        # Shamir share of the joint key, and the Lagrange-scaled keys of the
        # active sets it has been part of.
        self.shamir_point: Optional[int] = None
        self._shamir: Optional[Dict[str, Any]] = None
        self._shamir_received: Dict[int, Any] = {}
        self._active_keys: Dict[Tuple[int, ...], Any] = {}
        # A key holder that is offline takes no part in threshold decryptions
        # and refreshes (to simulate dropouts); any `threshold` online key
        # holders suffice.
        self.online = True

        if self.byzantine:
            logging.getLogger(__name__).warning(
                f"ATTENTION: Client {self.client_id} is a BYZANTINE client, attack: {self.attack_type}"
            )

    def apply_training_config(self, config: Dict[str, Any]):
        """Apply training settings required by the aggregator (e.g. FedProx's mu).

        Settings the client already chose explicitly are kept.
        """
        mu = config.get('proximal_mu')
        if mu is not None and self.proximal_mu == 0.0:
            self.proximal_mu = float(mu)

    def _proximal_callback(self, global_model_weights: List[np.ndarray]):
        """Keras callback applying the FedProx proximal step after every batch.

        After each optimizer step the trainable weights are mapped through the
        proximal operator of (mu/2) ||w - w_global||^2 with step size eta (the
        local learning rate): w <- (w + eta mu w_global) / (1 + eta mu). This
        proximal-gradient form of FedProx's local objective only uses the
        Keras callback API, so it works with tf.keras and Keras 3 alike.
        """
        import importlib

        keras_module = importlib.import_module(type(self.model).__module__.split('.')[0])
        base = keras_module.callbacks.Callback

        # Global values of the trainable variables, matched by position in
        # model.weights (get_weights() follows the same order).
        trainable_ids = {id(v) for v in self.model.trainable_weights}
        targets = [
            (v, np.asarray(g)) for v, g in zip(self.model.weights, global_model_weights) if id(v) in trainable_ids
        ]
        factor = self.local_lr * self.proximal_mu

        class _Proximal(base):  # type: ignore[valid-type,misc]  # the Keras backend's Callback
            def on_train_batch_end(self, batch, logs=None):
                for variable, global_value in targets:
                    variable.assign((variable.numpy() + factor * global_value) / (1.0 + factor))

        return _Proximal()

    def add_payload_item_config(self, name, type, encrypt=False):
        """Configure how a specific payload item should be handled"""
        self._payload_config[name] = {'type': type, 'encrypt': encrypt}

    def set_deterministic_training(self, seed=42):
        """Ensure deterministic training across all random sources."""
        # Set Python random seed
        random.seed(seed)

        # Set NumPy random seed
        np.random.seed(seed)

        # TensorFlow is imported here rather than at module level so that the
        # FHE and aggregation code can be used (and tested) without it.
        try:
            import tensorflow as tf
        except ImportError:
            tf = None

        if tf is not None:
            tf.random.set_seed(seed)
            # Enable deterministic operations in TensorFlow (if not already set)
            try:
                tf.config.experimental.enable_op_determinism()
            except (AttributeError, RuntimeError):
                # For older TensorFlow versions or if already enabled
                os.environ['TF_DETERMINISTIC_OPS'] = '1'
        else:
            try:
                import keras

                keras.utils.set_random_seed(seed)
            except ImportError:
                pass

    def connect_to_fhe_service(self, fhe_manager):
        """Connect to FHE service - legacy method for compatibility."""
        self.connect_to_server({}, fhe_manager)

    def connect_to_server(self, public_context: dict, fhe_manager: Any):
        """Receive the session's public context and the manager used to encrypt (None: plaintext)."""
        # State: UNINITIALIZED -> CONNECTING
        if self.state_machine:
            self.state_machine.transition_to(ClientState.CONNECTING)

        self.encryption_service = fhe_manager
        secure_mode = "secure (FHE)" if fhe_manager else "non-secure (plaintext)"
        logging.getLogger(__name__).info(f"Client {self.client_id} connected in {secure_mode} mode.")

        # State: CONNECTING -> CONNECTED -> IDLE
        if self.state_machine:
            self.state_machine.transition_to(ClientState.CONNECTED)
            self.state_machine.transition_to(ClientState.IDLE)

    # --- Single-key setup ---
    def generate_single_key_material(self, fhe_manager: Any) -> Any:
        """Generate the shared key pair on this client and keep the secret key.

        Returns a public view of the manager (crypto context and public key,
        no secret key), which is all the server receives.
        """
        logging.getLogger(__name__).info(f"Client {self.client_id} generating the single-key key pair...")
        fhe_manager.generate_crypto_context_and_keys()
        self.encryption_service = fhe_manager
        return fhe_manager.public_view()

    # --- Methods for the threshold (multiparty) FHE protocol ---
    # Each key holder keeps its secret share and only ever outputs public
    # material: public-key shares, evaluation-key shares and partial
    # decryptions. The ThresholdChannel combines them; see OpenFHE's
    # threshold-fhe examples for the underlying protocol.

    @property
    def secret_key_share(self) -> Any:
        """The client's additive key share with an n-of-n threshold (its only
        one); None if it holds none (or holds a Shamir share instead)."""
        if not self.key_shares:
            return None
        if len(self.key_shares) > 1:
            raise RuntimeError(
                f"Client {self.client_id} holds {len(self.key_shares)} replicated key shares; " f"see key_shares."
            )
        return next(iter(self.key_shares.values()))

    def _share(self, share_id: Optional[int]) -> Any:
        if share_id is None:
            if len(self.key_shares) != 1:
                raise RuntimeError(
                    f"Client {self.client_id} holds {len(self.key_shares)} key shares: " f"name the share (share_id)."
                )
            return next(iter(self.key_shares.values()))
        if share_id not in self.key_shares:
            raise RuntimeError(f"Client {self.client_id} does not hold key share {share_id}.")
        return self.key_shares[share_id]

    def generate_public_key_share(self, cc: Any, previous_public_key: Any = None, share_id: int = 0) -> Any:
        """Draw a secret share and return the public key extended with it.

        The first share starts the chain (previous_public_key=None); each next
        share extends the previous public key. The last output is the joint
        public key.
        """
        logging.getLogger(__name__).info(f"Client {self.client_id} generating key share {share_id}...")
        keys = cc.KeyGen() if previous_public_key is None else cc.MultipartyKeyGen(previous_public_key)
        self.key_shares[share_id] = keys.secretKey
        return keys.publicKey

    def export_key_share(self, share_id: int) -> bytes:
        """A replicated share, serialised for another holder of the same share
        (sent over a private channel between key holders, t < n only)."""
        return openfhe.Serialize(self._share(share_id), openfhe.BINARY)

    def receive_key_share(self, share_id: int, blob: bytes):
        """Store a replicated share received from the key holder that drew it."""
        self.key_shares[share_id] = openfhe.DeserializePrivateKeyString(blob, openfhe.BINARY)

    def generate_relinearization_key_share(self, cc: Any, accumulated_key: Any = None, share_id: int = 0) -> Any:
        """Round 1 of the joint relinearization key: a key-switching share for s_j^2."""
        sk = self._share(share_id)
        if accumulated_key is None:
            return cc.KeySwitchGen(sk, sk)
        return cc.MultiKeySwitchGen(sk, sk, accumulated_key)

    def multiply_relinearization_key(
        self, cc: Any, joint_switch_key: Any, joint_key_tag: str, share_id: int = 0
    ) -> Any:
        """Round 2 of the joint relinearization key: multiply the joint key by s_j."""
        return cc.MultiMultEvalKey(self._share(share_id), joint_switch_key, joint_key_tag)

    def generate_sum_key_share(self, cc: Any, accumulated_keys: Any = None, share_id: int = 0) -> Any:
        """Share of the joint rotation keys used by EvalSum."""
        sk = self._share(share_id)
        if accumulated_keys is None:
            cc.EvalSumKeyGen(sk)
            return cc.GetEvalSumKeyMap(sk.GetKeyTag())
        return cc.MultiEvalSumKeyGen(sk, accumulated_keys, sk.GetKeyTag())

    # --- Shamir t-of-n (Mouchet et al.), see core/shamir.py ---
    def deal_shamir_shares(self, points: Dict[int, int], t: int) -> Dict[int, Any]:
        """Re-share this key holder's additive key share with a Shamir t-of-n
        sharing. points: key holder index -> evaluation point (this one's
        included). Returns, per point, the share to send to that key holder
        over a private channel (this key holder's own share included)."""
        from . import shamir

        sk = self._share(None)
        template, moduli, towers = shamir.key_to_towers(sk)
        self._shamir = {'template': template, 'moduli': moduli}
        return shamir.deal(towers, moduli, sorted(points.values()), t)

    def receive_shamir_share(self, from_point: int, towers: Any):
        """A Shamir share of another key holder's additive share, at this key holder's point."""
        self._shamir_received[from_point] = towers

    def finish_shamir(self, point: int, num_holders: int):
        """Sum the received shares into this key holder's Shamir share of the
        joint key, and erase the additive share, which is no longer needed."""
        from . import shamir

        if self._shamir is None:
            raise RuntimeError(f"Client {self.client_id} has not dealt its Shamir shares.")
        if len(self._shamir_received) != num_holders:
            raise RuntimeError(
                f"Client {self.client_id} received {len(self._shamir_received)} Shamir shares, "
                f"expected {num_holders}."
            )
        self._shamir['share'] = shamir.add(list(self._shamir_received.values()), self._shamir['moduli'])
        self._shamir_received = {}
        self.shamir_point = point
        self.key_shares = {}
        self._active_keys = {}

    def _active_key(self, active_points: Tuple[int, ...]) -> Any:
        """This key holder's additive share of the joint key within the active
        set: its Shamir share times its Lagrange coefficient at 0."""
        from . import shamir

        if self._shamir is None or 'share' not in self._shamir or self.shamir_point is None:
            raise RuntimeError(f"Client {self.client_id} does not hold a Shamir key share.")
        key = self._active_keys.get(active_points)
        if key is None:
            moduli = self._shamir['moduli']
            factors = [shamir.lagrange_at_zero(active_points, self.shamir_point, q) for q in moduli]
            key = shamir.towers_to_key(self._shamir['template'], shamir.scale(self._shamir['share'], moduli, factors))
            self._active_keys = {active_points: key}  # keep the latest active set only
        return key

    def _key_for(self, share_id: Optional[int], active: Optional[Tuple[int, ...]]) -> Any:
        return self._active_key(tuple(active)) if active is not None else self._share(share_id)

    def get_refresh_shares(
        self,
        cc: Any,
        c1_parts: List[Any],
        randoms: List[Any],
        share_id: Optional[int] = None,
        active: Optional[Tuple[int, ...]] = None,
    ) -> List[Any]:
        """Key holder's part of an interactive refresh (ThresholdChannel.refresh),
        with one replicated share, or with its Shamir share within an active set."""
        sk = self._key_for(share_id, active)
        return [cc.IntMPBootDecrypt(sk, c1, a) for c1, a in zip(c1_parts, randoms)]

    def get_decryption_share(
        self,
        cc: Any,
        ciphertext: Any,
        lead: bool = False,
        share_id: Optional[int] = None,
        active: Optional[Tuple[int, ...]] = None,
    ) -> Any:
        """Partial decryption of one ciphertext with one of this client's key shares.

        Exactly one share per ciphertext produces the lead partial decryption;
        the others produce main ones. With Shamir sharing, `active` is the set
        of evaluation points of the key holders taking part.
        """
        sk = self._key_for(share_id, active)
        raw_ciphertext = ciphertext.data if isinstance(ciphertext, onp.FHETensor) else ciphertext
        if lead:
            return cc.MultipartyDecryptLead([raw_ciphertext], sk)[0]
        return cc.MultipartyDecryptMain([raw_ciphertext], sk)[0]

    def decrypt_model_chunks(self, encrypted_chunks: List[Any]) -> List[np.ndarray]:
        """
        Decrypts the global model chunks using the single-key manager.
        Returns a list of padded, decrypted chunks.
        """
        if not self.encryption_service:
            raise PermissionError("Client cannot decrypt without an FHE service.")

        # The FHE manager's decrypt method returns a list of padded chunks.
        # The client simply passes this result up to the orchestrator.
        return self.encryption_service.decrypt(encrypted_chunks)

    # ----------------------------------------------------

    def _flatten_weights(self, weights: List[np.ndarray]) -> np.ndarray:
        return np.concatenate([w.flatten() for w in weights])

    # --- Some Byzantine Attack Methods ---
    def _sign_flipping_attack(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        logging.getLogger(__name__).warning(f"Client {self.client_id} is performing a SIGN-FLIPPING attack.")
        return [-w for w in weights]

    def _random_noise_attack(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        scale = self.attack_args.get("scale", 1.0)
        logging.getLogger(__name__).warning(
            f"Client {self.client_id} is performing a RANDOM NOISE attack with scale {scale}."
        )
        return [w + self._rng.normal(loc=0, scale=scale, size=w.shape).astype(w.dtype) for w in weights]

    def _gradient_ascent_attack(self):
        logging.getLogger(__name__).warning(f"Client {self.client_id} is performing a GRADIENT ASCENT attack.")
        original_lr = self.model.optimizer.learning_rate.numpy()
        self.model.optimizer.learning_rate.assign(-abs(original_lr))
        return original_lr

    def _label_shuffling_attack(self, y_train):
        logging.getLogger(__name__).warning(f"Client {self.client_id} is performing a LABEL SHUFFLING attack.")
        y_shuffled = np.copy(y_train)
        self._rng.shuffle(y_shuffled)
        return y_shuffled

    #: Attributes local training needs, copied to a worker process when the
    #: session trains clients in parallel (see training_replica).
    TRAINING_STATE = (
        'client_id',
        'model_fn',
        'x_train',
        'y_train',
        'local_epochs',
        'local_lr',
        'verbose',
        'byzantine',
        'attack_type',
        'attack_args',
        'deterministic_seed',
        'proximal_mu',
        '_rng',
    )

    def training_replica(self) -> 'FederatedClient':
        """A copy holding only what train_locally needs, without the model
        (rebuilt with model_fn where the copy is used) or any key material.
        The copy is pickled to a worker process when clients train in
        parallel."""
        replica = FederatedClient.__new__(FederatedClient)
        replica.__dict__.update({k: getattr(self, k) for k in self.TRAINING_STATE})
        replica.model = None
        return replica

    def train_locally(self, global_model_weights: List[np.ndarray]) -> Tuple[List[np.ndarray], float]:
        """Local training on the global model, with the attacks that act on
        training (label shuffling, gradient ascent). Returns (weights, seconds).

        Runs in the client's process, or in a worker process on a
        training_replica when the session trains clients in parallel.
        """
        if self.model is None:
            self.model = self.model_fn()
        # Set deterministic training only if a seed is provided
        if self.deterministic_seed is not None:
            self.set_deterministic_training(self.deterministic_seed)

        self.model.set_weights(global_model_weights)
        original_lr = self.model.optimizer.learning_rate.numpy()
        self.model.optimizer.learning_rate.assign(self.local_lr)

        x_train_to_use, y_train_to_use = self.x_train, self.y_train

        if self.byzantine and self.attack_type == "gradient_ascent":
            self._gradient_ascent_attack()
        if self.byzantine and self.attack_type == "label_shuffling":
            y_train_to_use = self._label_shuffling_attack(self.y_train)

        start_time = time.time()
        batch_size = 32
        steps_per_epoch = len(x_train_to_use) // batch_size
        callbacks = [self._proximal_callback(global_model_weights)] if self.proximal_mu > 0 else []
        self.model.fit(
            x_train_to_use,
            y_train_to_use,
            epochs=self.local_epochs,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            shuffle=True,
            verbose=self.verbose,
            callbacks=callbacks,
        )
        local_train_time = time.time() - start_time

        self.model.optimizer.learning_rate.assign(original_lr)
        return self.model.get_weights(), local_train_time

    def execute_training_round(
        self,
        global_model_weights: List[np.ndarray],
        trained: Optional[Tuple[List[np.ndarray], float]] = None,
    ) -> Tuple[Any, float]:
        """Train on the global model, apply the attack if any, and return
        (encrypted update or payload, weight).

        trained: (weights, seconds) when the local training already ran in a
        worker process (see train_locally); the client then only applies the
        attacks on its update, computes its metrics and encrypts.
        """
        # State: IDLE -> RECEIVING_MODEL
        if self.state_machine:
            self.state_machine.transition_to(ClientState.RECEIVING_MODEL)

        # State: RECEIVING_MODEL -> TRAINING (skip DECRYPTING for plaintext)
        if self.state_machine:
            self.state_machine.transition_to(ClientState.TRAINING)

        if trained is None:
            local_weights, local_train_time = self.train_locally(global_model_weights)
        else:
            local_weights, local_train_time = trained
            self.model.set_weights(local_weights)  # the metrics evaluate the trained model

        # Prefer an explicit client-side benchmark manager if provided, otherwise fall back to the
        # encryption service's benchmark manager (used in FHE mode).
        bm = getattr(self, 'benchmark_manager', None)
        if not bm and self.encryption_service:
            bm = getattr(self.encryption_service, 'benchmark_manager', None)
        if bm:
            bm.log_event(self.client_id, 'Local Train Time', local_train_time)

        if self.byzantine and self.attack_type == "sign_flipping":
            local_weights = self._sign_flipping_attack(local_weights)
        if self.byzantine and self.attack_type == "random_noise":
            local_weights = self._random_noise_attack(local_weights)

        if self.encryption_service:
            # State: TRAINING -> ENCRYPTING_UPDATE
            if self.state_machine:
                self.state_machine.transition_to(ClientState.ENCRYPTING_UPDATE)

            encryption_start = time.time()
            flat_local_weights = self._flatten_weights(local_weights)
            weight_chunks = self.encryption_service.split_vector(flat_local_weights)

            encrypted_chunks = self.encryption_service.encrypt(weight_chunks, self.client_id)
            if bm:
                bm.log_event(self.client_id, 'Encryption Time', time.time() - encryption_start, unit='seconds')

            # Track FHE bandwidth: the size of the serialized ciphertexts that
            # would be sent. (The previous estimate multiplied polynomial
            # objects or Python object sizes by 16, unrelated to the payload.)
            if bm:  # Using the benchmark manager from earlier in the method
                total_size = sum(
                    len(openfhe.Serialize(chunk.data if isinstance(chunk, onp.FHETensor) else chunk, openfhe.BINARY))
                    for chunk in encrypted_chunks
                )

                # Log with the correct metric name from BenchmarkProfile.FHE_BANDWIDTH
                bm.log_event(self.client_id, 'Network Transfer Size', total_size, unit='bytes')

            # State: ENCRYPTING_UPDATE -> SENDING_UPDATE -> WAITING
            if self.state_machine:
                self.state_machine.transition_to(ClientState.SENDING_UPDATE)
                self.state_machine.transition_to(ClientState.WAITING)

            # Return payload or legacy tuple based on mode
            if self.use_payload_mode:
                return self._create_payload(encrypted_chunks, local_weights)
            else:
                return (encrypted_chunks, self.weight)
        else:
            flat_local_weights = self._flatten_weights(local_weights)

            # State: TRAINING -> SENDING_UPDATE -> WAITING (plaintext)
            if self.state_machine:
                self.state_machine.transition_to(ClientState.SENDING_UPDATE)
                self.state_machine.transition_to(ClientState.WAITING)

            # Return payload or legacy tuple based on mode
            if self.use_payload_mode:
                return self._create_payload(flat_local_weights, local_weights)
            else:
                return (flat_local_weights, self.weight)

    def _create_payload(self, model_data: Any, original_weights: List[np.ndarray]):
        """Create a ClientPayload with model update and optional metrics"""
        from .payload import PayloadBuilder

        builder = PayloadBuilder(client_id=self.client_id, weight=self.weight)

        # Add model update (encrypted or plaintext)
        is_encrypted = self.encryption_service is not None
        builder.add_model_update(model_data, encrypted=is_encrypted)

        # Determine extra metrics to add (even if no validation data is provided)
        extra_metrics: Dict[str, Any] = {}
        if self.custom_metrics_fn is not None:
            # Pass model, validation data, and previous weights as context
            prev_weights = getattr(self, '_prev_global_weights', None)
            extra_metrics = (
                self.custom_metrics_fn(self.model, self.validation_data, previous_weights=prev_weights) or {}
            )

        # Add local training metrics if validation data available
        if self.validation_data is not None:
            # Traditional metrics
            if len(self.validation_data) >= 2:
                x_val, y_val = self.validation_data[0], self.validation_data[1]
                loss, accuracy = self.model.evaluate(x_val, y_val, verbose=0)
                builder.add_statistic("local_accuracy", accuracy, encrypted=False)
                builder.add_statistic("local_loss", loss, encrypted=False)

        # Add metrics from custom hook
        for name, value in extra_metrics.items():
            # Check if this metric should be encrypted according to client config
            should_encrypt = self._payload_config.get(name, {}).get('encrypt', False)

            # If encryption is requested but we have no encryption service, fallback to plaintext
            if should_encrypt and self.encryption_service:
                # One ciphertext holding the value in every slot
                encrypted_val = self.encryption_service.encrypt_scalar(value, self.client_id)
                builder.add_custom(name, encrypted_val, encrypted=True)
            else:
                builder.add_statistic(name, value, encrypted=False)

        return builder.build()
