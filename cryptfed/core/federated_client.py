from typing import List, Callable, Any, Tuple, Dict
import numpy as np
import time
from openfhe import *
import openfhe_numpy as onp
import logging
import random
import os

try:
    from .protocol_state import ClientStateMachine, ClientState
    STATE_MACHINE_AVAILABLE = True
except ImportError:
    STATE_MACHINE_AVAILABLE = False
    ClientStateMachine = None
    ClientState = None

class FederatedClient:
    """
    Represents a client in the FL system, with optional Byzantine behavior and
    full support for single-key and threshold FHE protocols.
    """
    def __init__(self, client_id: str, model_fn: Callable, x_train: np.ndarray, y_train: np.ndarray, local_epochs: int,
                 local_lr: float = 0.001,
                 verbose: int = 0,
                 chunking_strategy: str = 'flatten',
                 byzantine: bool = False, attack_type: str = None, attack_args: Dict = None,
                 deterministic_seed: int = None,
                 use_payload_mode: bool = False, #Payload mode allows for more modularity
                 validation_data: Tuple = None,
                 custom_metrics_fn: Callable = None,
                 proximal_mu: float = 0.0):
        self.client_id = client_id
        self.deterministic_seed = deterministic_seed

        # Ensure the dataset size is divisible by the batch size to prevent warnings.
        batch_size = 32
        num_samples = len(x_train)
        samples_to_keep = (num_samples // batch_size) * batch_size
        self.x_train = x_train[:samples_to_keep]
        self.y_train = y_train[:samples_to_keep]

        self.weight = len(self.x_train)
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
        self.encryption_service = None
        self.byzantine = byzantine
        self.attack_type = attack_type
        self.attack_args = attack_args or {}

        # Modular payload support (optional)
        self.use_payload_mode = use_payload_mode
        self.validation_data = validation_data
        self.custom_metrics_fn = custom_metrics_fn
        self._payload_config = {}
        self._prev_global_weights = None

        # FedProx proximal term (mu/2) ||w - w_global||^2; 0 disables it.
        if proximal_mu < 0:
            raise ValueError("proximal_mu must be non-negative.")
        self.proximal_mu = proximal_mu

        # State machine (will be set by orchestrator if enabled)
        self.state_machine = None

        # State for Threshold Cryptography
        self.secret_key_share = None
        self.public_key_share = None

        if self.byzantine:
            logging.getLogger(__name__).warning(f"ATTENTION: Client {self.client_id} is a BYZANTINE client, attack: {self.attack_type}")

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
        targets = [(v, np.asarray(g)) for v, g in zip(self.model.weights, global_model_weights)
                   if id(v) in trainable_ids]
        factor = self.local_lr * self.proximal_mu

        class _Proximal(base):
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

        # Set environment variables for determinism
        os.environ['PYTHONHASHSEED'] = str(seed)

    def connect_to_fhe_service(self, fhe_manager):
        """Connect to FHE service - legacy method for compatibility."""
        self.connect_to_server({}, fhe_manager)

    def connect_to_server(self, public_context: dict, fhe_manager: Any):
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

    def _require_share(self):
        if self.secret_key_share is None:
            raise RuntimeError(f"Client {self.client_id} does not hold a secret key share.")

    def generate_public_key_share(self, cc: Any, previous_public_key: Any = None) -> Any:
        """Draw a secret share and return the public key extended with it.

        The first party starts the chain (previous_public_key=None); each next
        party extends the previous party's public key. The last output is the
        joint public key.
        """
        logging.getLogger(__name__).info(f"Client {self.client_id} generating its key share...")
        keys = cc.KeyGen() if previous_public_key is None else cc.MultipartyKeyGen(previous_public_key)
        self.secret_key_share = keys.secretKey
        self.public_key_share = keys.publicKey
        return keys.publicKey

    def generate_relinearization_key_share(self, cc: Any, accumulated_key: Any = None) -> Any:
        """Round 1 of the joint relinearization key: a key-switching share for s_i^2."""
        self._require_share()
        if accumulated_key is None:
            return cc.KeySwitchGen(self.secret_key_share, self.secret_key_share)
        return cc.MultiKeySwitchGen(self.secret_key_share, self.secret_key_share, accumulated_key)

    def multiply_relinearization_key(self, cc: Any, joint_switch_key: Any, joint_key_tag: str) -> Any:
        """Round 2 of the joint relinearization key: multiply the joint key by s_i."""
        self._require_share()
        return cc.MultiMultEvalKey(self.secret_key_share, joint_switch_key, joint_key_tag)

    def generate_sum_key_share(self, cc: Any, accumulated_keys: Any = None) -> Any:
        """Share of the joint rotation keys used by EvalSum."""
        self._require_share()
        if accumulated_keys is None:
            cc.EvalSumKeyGen(self.secret_key_share)
            return cc.GetEvalSumKeyMap(self.secret_key_share.GetKeyTag())
        return cc.MultiEvalSumKeyGen(self.secret_key_share, accumulated_keys, self.public_key_share.GetKeyTag())

    def get_decryption_share(self, cc: Any, ciphertext: Any, lead: bool = False) -> Any:
        """Partial decryption of one ciphertext with this client's secret share.

        Exactly one party per ciphertext produces the lead share; the others
        produce main shares.
        """
        self._require_share()
        raw_ciphertext = ciphertext.data if isinstance(ciphertext, onp.FHETensor) else ciphertext
        if lead:
            return cc.MultipartyDecryptLead([raw_ciphertext], self.secret_key_share)[0]
        return cc.MultipartyDecryptMain([raw_ciphertext], self.secret_key_share)[0]

    # --- UPDATED METHOD FOR SINGLE-KEY DECRYPTION ---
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
        logging.getLogger(__name__).warning(f"Client {self.client_id} is performing a RANDOM NOISE attack with scale {scale}.")
        return [w + np.random.normal(loc=0, scale=scale, size=w.shape).astype(w.dtype) for w in weights]

    def _gradient_ascent_attack(self):
        logging.getLogger(__name__).warning(f"Client {self.client_id} is performing a GRADIENT ASCENT attack.")
        original_lr = self.model.optimizer.learning_rate.numpy()
        self.model.optimizer.learning_rate.assign(-abs(original_lr))
        return original_lr

    def _label_shuffling_attack(self, y_train):
        logging.getLogger(__name__).warning(f"Client {self.client_id} is performing a LABEL SHUFFLING attack.")
        y_shuffled = np.copy(y_train)
        np.random.shuffle(y_shuffled)
        return y_shuffled

    def execute_training_round(self, global_model_weights: List[np.ndarray]) -> Tuple[Any, float]:
        # State: IDLE -> RECEIVING_MODEL
        if self.state_machine:
            self.state_machine.transition_to(ClientState.RECEIVING_MODEL)

        # Set deterministic training only if a seed is provided
        if self.deterministic_seed is not None:
            self.set_deterministic_training(self.deterministic_seed)

        #print(f"--- Client {self.client_id} starting training round ---")
        self.model.set_weights(global_model_weights)

        # State: RECEIVING_MODEL -> TRAINING (skip DECRYPTING for plaintext)
        if self.state_machine:
            self.state_machine.transition_to(ClientState.TRAINING)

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
        self.model.fit(x_train_to_use, y_train_to_use,
                       epochs=self.local_epochs,
                       batch_size=batch_size,
                       steps_per_epoch=steps_per_epoch,
                       shuffle=True,
                       verbose=self.verbose,
                       callbacks=callbacks)
        local_train_time = time.time() - start_time

        self.model.optimizer.learning_rate.assign(original_lr)

        # Prefer an explicit client-side benchmark manager if provided, otherwise fall back to the
        # encryption service's benchmark manager (used in FHE mode).
        bm = getattr(self, 'benchmark_manager', None)
        if not bm and self.encryption_service:
            bm = getattr(self.encryption_service, 'benchmark_manager', None)
        if bm:
            bm.log_event(self.client_id, 'Local Train Time', local_train_time)

        local_weights = self.model.get_weights()

        if self.byzantine and self.attack_type == "sign_flipping":
            local_weights = self._sign_flipping_attack(local_weights)
        if self.byzantine and self.attack_type == "random_noise":
            local_weights = self._random_noise_attack(local_weights)

        if self.encryption_service:
            # State: TRAINING -> ENCRYPTING_UPDATE
            if self.state_machine:
                self.state_machine.transition_to(ClientState.ENCRYPTING_UPDATE)

            flat_local_weights = self._flatten_weights(local_weights)
            weight_chunks = self.encryption_service.split_vector(flat_local_weights)

            encrypted_chunks = self.encryption_service.encrypt(weight_chunks, self.client_id)

            # Track FHE bandwidth
            if bm:  # Using the benchmark manager from earlier in the method
                # Calculate approximate size based on the scheme type
                total_size = 0
                import sys

                for chunk in encrypted_chunks:
                    try:
                        if isinstance(chunk, onp.FHETensor):  # CKKS type (FHETensor)
                            # For CKKS tensors, use numpy array size
                            total_size += chunk.data.size * 16  # Approximate size per complex number
                        else:  # OpenFHE type or other
                            if hasattr(chunk, 'GetElements'):
                                elements = chunk.GetElements()
                                # If elements is a list, sum its components
                                if isinstance(elements, list):
                                    total_size += sum(elements) * 16
                                else:
                                    total_size += elements * 16
                            else:
                                # Fallback to system size
                                total_size += sys.getsizeof(chunk)
                    except Exception:
                        # Fallback if any estimation fails
                        total_size += sys.getsizeof(chunk)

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
        extra_metrics = {}
        if self.custom_metrics_fn is not None:
            # Pass model, validation data, and previous weights as context
            prev_weights = getattr(self, '_prev_global_weights', None)
            extra_metrics = self.custom_metrics_fn(self.model, self.validation_data, previous_weights=prev_weights) or {}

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
                # Encrypt the scalar value using the encryption service
                # We wrap it in a list as the encrypt method typically expects a list of chunks
                encrypted_val = self.encryption_service.encrypt([np.array([value])], self.client_id)
                builder.add_custom(name, encrypted_val, encrypted=True)
            else:
                builder.add_statistic(name, value, encrypted=False)

        return builder.build()
