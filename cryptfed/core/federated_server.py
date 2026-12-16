"""The federated server: holds the encrypted global model and aggregates.

The server never holds a secret key. In single-key mode it keeps a public
view of the FHE manager; in threshold mode it only relays public shares
between the key holders (ThresholdChannel).
"""

from typing import Callable, List, Any, Dict, Optional
import numpy as np
import logging

from ..aggregators import aggregator_registry
from ..fhe import fhe_manager_registry
from .benchmark_manager import BenchmarkManager
from .federated_client import FederatedClient
from .threshold_channel import ThresholdChannel, check_threshold, decryption_shares, keygen_shares

from .protocol_state import ServerStateMachine, ServerState, ProtocolCoordinator
from ..models import as_model


class FederatedServer:
    """
    A stateful cryptographic worker. It holds an encrypted model and performs
    aggregation, but it holds no secret key and cannot decrypt: in single-key
    mode it only has a public view of the FHE manager, in threshold mode it
    only relays public shares through the ThresholdChannel. Decryptions are
    run by the CrypTFed orchestrator through the clients.
    """

    def __init__(
        self,
        model_fn: Callable,
        crypto_setting: str = "single_key",
        threshold_parties: int = 3,
        aggregator_name: str = "auto",
        aggregator_args: Optional[Dict] = None,
        use_fhe: bool = True,
        fhe_scheme: str = "ckks",
        enable_benchmarking: bool = True,
        decryption_threshold: Optional[int] = None,
        threshold_sharing: str = "shamir",
        benchmark_manager: Optional['BenchmarkManager'] = None,
        x_test: np.ndarray = None,
        y_test: np.ndarray = None,
        protocol_coordinator: Optional['ProtocolCoordinator'] = None,
        custom_aggregation: Any = None,
        fhe_device: str = "cpu",
    ):

        self.use_fhe = use_fhe
        self.crypto_setting = crypto_setting if self.use_fhe else "single_key"
        self.fhe_scheme = fhe_scheme

        # Initialize state machine if coordinator provided
        self.state_machine: Optional[ServerStateMachine] = None
        if protocol_coordinator:
            self.state_machine = protocol_coordinator.register_server()

        if self.crypto_setting == "threshold" and "threshold" not in self.fhe_scheme:
            raise ValueError(
                f"Crypto setting is 'threshold' but FHE scheme '{self.fhe_scheme}' is not a threshold scheme."
            )
        if self.crypto_setting == "single_key" and "threshold" in self.fhe_scheme:
            raise ValueError(
                f"Crypto setting is 'single_key' but FHE scheme '{self.fhe_scheme}' is a threshold scheme."
            )

        self.threshold_parties = threshold_parties
        # t of the threshold_parties key holders decrypt (default: all of them)
        self.decryption_threshold: Optional[int] = None
        self.threshold_sharing = threshold_sharing
        if self.crypto_setting == "threshold":
            self.decryption_threshold = check_threshold(threshold_parties, decryption_threshold, threshold_sharing)
        elif decryption_threshold is not None:
            raise ValueError("decryption_threshold only applies to crypto_setting='threshold'.")
        self.key_holders: List[FederatedClient] = []  # clients holding a secret key share (threshold mode)
        self.threshold_channel: Optional[ThresholdChannel] = None
        self.all_clients: List[FederatedClient] = []
        # Allow an external BenchmarkManager to be supplied (useful for tests/plots)
        self.benchmark_manager: Optional[BenchmarkManager]
        if benchmark_manager is not None:
            self.benchmark_manager = benchmark_manager
        else:
            self.benchmark_manager = BenchmarkManager() if enable_benchmarking else None

        # Store test data for metrics collection
        self.x_test = x_test
        self.y_test = y_test
        # Unused, but building it keeps the random initialisation of seeded
        # sessions (and so published results) as they were.
        self._model_for_eval = model_fn() if x_test is not None else None

        # Typed Any: the attributes the server uses (cc, slot_count,
        # quantization_scale, ...) depend on the scheme's manager class.
        self.fhe_manager: Any = None
        if self.use_fhe:
            if self.fhe_scheme not in fhe_manager_registry:
                raise ValueError(f"Unknown FHE scheme: '{self.fhe_scheme}'.")
            fhe_manager_class = fhe_manager_registry[self.fhe_scheme]
            fhe_manager_init_args: Dict[str, Any] = {'benchmark_manager': self.benchmark_manager}
            if self.fhe_scheme in ["threshold_bfv", "threshold_bgv", "threshold_ckks"]:
                # OpenFHE's noise estimates count the parties of the key generation
                n, sharing = self.threshold_parties, self.threshold_sharing
                t = self.decryption_threshold or n  # always set in threshold mode
                fhe_manager_init_args['threshold'] = max(keygen_shares(n, t, sharing), decryption_shares(n, t, sharing))
            self.fhe_manager = fhe_manager_class(**fhe_manager_init_args)
            if 'threshold' in self.fhe_scheme:
                # partial shares fused per decryption or refresh (sets a refresh's cost)
                self.fhe_manager.decryption_shares = decryption_shares(n, t, sharing)

        if custom_aggregation is not None:
            if aggregator_name not in ("auto", None) or aggregator_args:
                raise ValueError("Pass either custom_aggregation or aggregator_name/aggregator_args, not both.")
            from ..aggregators.compiled_aggregator import CompiledAggregator

            aggregator_class: Any = CompiledAggregator
            aggregator_name = f"custom:{getattr(custom_aggregation, 'name', 'aggregation')}"
            self.aggregator: Any = CompiledAggregator(custom_aggregation, benchmark_manager=self.benchmark_manager)
        else:
            if aggregator_name == "auto":
                aggregator_name = "fedavg" if self.use_fhe else "plaintext_fedavg"

            aggregator_class = aggregator_registry.get(aggregator_name)

            # Never fall back to plaintext silently: a typo in the aggregator name
            # (or a missing OpenFHE install) used to disable encryption with only a
            # printed warning.
            if aggregator_class is None:
                raise ValueError(
                    f"Unknown or unavailable aggregator '{aggregator_name}'. "
                    f"Available: {sorted(k for k, v in aggregator_registry.items() if v is not None)}."
                )

            self.aggregator = aggregator_class(benchmark_manager=self.benchmark_manager, **(aggregator_args or {}))
        supported = getattr(self.aggregator, 'supported_schemes', None)
        if self.use_fhe and supported is not None and self.fhe_scheme not in supported:
            raise ValueError(
                f"Aggregator '{aggregator_name}' supports the schemes {sorted(supported)} "
                f"under FHE, not '{self.fhe_scheme}'."
            )
        from ..compiler.gpu import parse_device

        parse_device(fhe_device)  # validates the spelling
        self.fhe_device = fhe_device
        if self.use_fhe and fhe_device != "cpu":
            if not getattr(self.aggregator, 'is_compiled', False) or 'ckks' not in self.fhe_scheme:
                raise ValueError(
                    f"fhe_device={fhe_device!r} evaluates compiled aggregations (custom rules and the built-in "
                    f"FedAvg) under CKKS; aggregator '{aggregator_name}' with '{self.fhe_scheme}' runs on the CPU."
                )
            self.aggregator.set_device(fhe_device)
        if self.use_fhe:
            logging.getLogger(__name__).info(
                f"Server initialized in '{self.crypto_setting}' mode. Scheme: {self.fhe_scheme}. Aggregator: {aggregator_class.__name__}."
            )
        else:
            logging.getLogger(__name__).info("Server initialized in Plaintext trusted mode. Aggregator: FedAvg.")
        self._model_template = as_model(model_fn())
        self.encrypted_global_model: Any = None  # The server's main state
        # The encrypted global model holds `divisor * model`. Integer schemes
        # cannot divide homomorphically, so their weighted sum is normalised by
        # whoever decrypts it; every other path leaves the divisor at 1.
        self.global_model_divisor = 1.0
        # Encrypted scalar a compiled aggregation divides the model by after
        # decryption (divide_at_decryption); the orchestrator has it decrypted
        # and multiplies it by pending_divisor_factor (fixed-point scales).
        self.pending_divisor = None
        self.pending_divisor_factor = 1.0

    @property
    def model_size(self) -> int:
        """Number of parameters of the model."""
        return int(sum(w.size for w in self._model_template.get_weights()))

    def prepare_compiled_aggregation(self, clients_per_round: int, weights: Optional[List[float]] = None):
        """Compile a custom aggregation and size the FHE context for it (before keys exist)."""
        return self.aggregator.prepare(
            clients_per_round, self.model_size, self.fhe_manager if self.use_fhe else None, weights=weights
        )

    def init_session(self, clients: Optional[List[FederatedClient]] = None):
        """Create the crypto context and keys for the session (nothing without FHE).

        Single-key mode: clients[0] generates the key pair and shares it with
        the clients. Threshold mode: the first threshold_parties clients become
        key holders and run the dealer-free key generation.
        """
        clients = clients or []
        # State: UNINITIALIZED -> INITIALIZING_CRYPTO or IDLE
        if self.state_machine:
            if self.use_fhe:
                self.state_machine.transition_to(ServerState.INITIALIZING_CRYPTO)
            else:
                self.state_machine.transition_to(ServerState.IDLE)
                return

        if not self.use_fhe:
            return

        if self.crypto_setting == "single_key":
            # The key pair is generated by a client and shared among clients
            # only; the server keeps a public view and can never decrypt.
            if not clients:
                raise ValueError("Single-key mode needs at least one client to generate the key pair.")
            self.fhe_manager = clients[0].generate_single_key_material(self.fhe_manager)
        elif self.crypto_setting == "threshold":
            if len(clients) < self.threshold_parties:
                raise ValueError(f"Not enough clients ({len(clients)}) for threshold ({self.threshold_parties})")

            cc = self.fhe_manager.generate_crypto_context()
            self.key_holders = clients[: self.threshold_parties]
            logging.getLogger(__name__).info(f"Selected {len(self.key_holders)} clients as key holders.")

            # Dealer-free key generation: the server relays public shares only.
            self.threshold_channel = ThresholdChannel(cc)
            joint_public_key = self.threshold_channel.collaborative_keygen(
                self.key_holders,
                with_sum_keys=self.fhe_manager.needs_sum_keys,
                threshold=self.decryption_threshold,
                sharing=self.threshold_sharing,
            )
            if self.benchmark_manager and self.threshold_channel.share_distribution_bytes:
                self.benchmark_manager.log_event(
                    'Key Generation',
                    'Key Share Distribution Bytes',
                    self.threshold_channel.share_distribution_bytes,
                    unit='bytes',
                )
            self.fhe_manager.set_joint_public_key(joint_public_key)

        # State: INITIALIZING_CRYPTO -> CRYPTO_READY
        if self.state_machine:
            self.state_machine.transition_to(ServerState.CRYPTO_READY)

    def initialize_encrypted_global_model(self):
        """Encrypt the initial model under the session's public key.

        The initial model is a public random initialisation, so this protects
        nothing: it only gives the first round the same encrypted global model
        as later rounds, where it is an encrypted aggregate (compiled rules
        read r.global_model as an encrypted input)."""
        initial_weights_list = self._model_template.get_weights()
        if not self.use_fhe:
            self.encrypted_global_model = initial_weights_list
            # In plaintext mode, no state transitions needed - model init is implicit
            return

        logging.getLogger(__name__).info("Server is encrypting the initial global model...")
        initial_weights_flat = np.concatenate([w.flatten() for w in initial_weights_list])
        weight_chunks = self.fhe_manager.split_vector(initial_weights_flat)
        self.encrypted_global_model = self.fhe_manager.encrypt(weight_chunks, "server_init")
        self.global_model_divisor = 1.0

        # State: CRYPTO_READY -> MODEL_INITIALIZED -> IDLE
        if self.state_machine:
            self.state_machine.transition_to(ServerState.MODEL_INITIALIZED)
            self.state_machine.transition_to(ServerState.IDLE)

    def encrypt_and_set_model(self, plaintext_vector: np.ndarray):
        """Encrypts a plaintext vector and sets it as the global model."""
        if not self.use_fhe:
            # In plaintext mode, just reshape and set
            temp_model = self._model_template
            current_pos = 0
            new_weights = []
            for layer in temp_model.get_weights():
                shape, size = layer.shape, layer.size
                new_weights.append(plaintext_vector[current_pos : current_pos + size].reshape(shape))
                current_pos += size
            self.encrypted_global_model = new_weights
            return

        logging.getLogger(__name__).info("Server is re-encrypting the new global model...")
        weight_chunks = self.fhe_manager.split_vector(plaintext_vector)
        self.encrypted_global_model = self.fhe_manager.encrypt(weight_chunks, "server_re_encrypt")
        self.global_model_divisor = 1.0

    def get_encrypted_global_model(self, for_broadcast: bool = False) -> Any:
        """
        A simple getter for the server's encrypted state.

        Args:
            for_broadcast: If True, transition to BROADCASTING_MODEL state
        """
        # State: IDLE -> BROADCASTING_MODEL (only when actually broadcasting to clients)
        if for_broadcast and self.state_machine and self.state_machine.current_state == ServerState.IDLE:
            self.state_machine.transition_to(ServerState.BROADCASTING_MODEL)
        return self.encrypted_global_model

    def aggregate_and_update(
        self,
        client_payloads: List[tuple],
        client_ids: Optional[List[str]] = None,
        global_model: np.ndarray = None,
        decrypt_fn: Optional[Callable] = None,
    ):
        """Securely aggregates client models and updates the internal encrypted global model state.

        Plaintext aggregators also receive the ids of the sending clients and
        the flat global model the clients started from, which stateful or
        update-based defences (FoolsGold, FLAME, server momentum) need.
        Interactive encrypted aggregators (SecureKrum) get decrypt_fn, a
        decryption service run by the clients' decryption parties.
        """
        if not client_payloads:
            return
        if getattr(self.aggregator, 'is_compiled', False):
            return self._aggregate_compiled_payloads(client_payloads, client_ids, global_model)

        # State: BROADCASTING_MODEL/IDLE -> RECEIVING_UPDATES -> AGGREGATING_UPDATES
        if self.state_machine:
            current = self.state_machine.current_state
            if current == ServerState.BROADCASTING_MODEL:
                self.state_machine.transition_to(ServerState.RECEIVING_UPDATES)
            elif current == ServerState.IDLE:
                self.state_machine.transition_to(ServerState.RECEIVING_UPDATES)
            # Now transition to aggregating
            if self.state_machine.current_state == ServerState.RECEIVING_UPDATES:
                self.state_machine.transition_to(ServerState.AGGREGATING_UPDATES)

        updates, weights = zip(*client_payloads)

        new_encrypted_model = None
        if not self.use_fhe:
            aggregated_vector = self.aggregator.aggregate(
                list(updates), list(weights), client_ids=client_ids, global_model=global_model
            )
            temp_model = self._model_template
            current_pos = 0
            new_weights = []
            for layer in temp_model.get_weights():
                shape, size = layer.shape, layer.size
                new_weights.append(aggregated_vector[current_pos : current_pos + size].reshape(shape))
                current_pos += size
            new_encrypted_model = new_weights
        elif getattr(self.aggregator, 'aggregates_whole_updates', False):
            new_encrypted_model = self.aggregator.aggregate_updates(
                list(updates),
                list(weights),
                cc=self.fhe_manager.cc,
                slot_count=self.fhe_manager.slot_count,
                decrypt_fn=decrypt_fn,
                client_ids=client_ids,
            )
        else:
            num_chunks = len(updates[0])
            aggregated_chunks = []
            for i in range(num_chunks):
                # A user-defined aggregator combining ciphertexts chunk by chunk
                # (the built-in rules are compiled, see _aggregate_compiled_payloads).
                chunks_for_this_index = [client_update[i] for client_update in updates]
                aggregated_chunk = self.aggregator.aggregate(
                    chunks_for_this_index, list(weights), cc=self.fhe_manager.cc, vec_len=self.fhe_manager.slot_count
                )
                aggregated_chunks.append(aggregated_chunk)
            new_encrypted_model = aggregated_chunks

        self.encrypted_global_model = new_encrypted_model
        self.global_model_divisor = float(getattr(self.aggregator, 'output_divisor', 1.0)) if self.use_fhe else 1.0

        # State: AGGREGATING_UPDATES -> MODEL_UPDATED -> IDLE
        if self.state_machine:
            self.state_machine.transition_to(ServerState.MODEL_UPDATED)
            self.state_machine.transition_to(ServerState.IDLE)

        # Track memory usage if benchmarking is enabled
        if self.benchmark_manager:
            import psutil

            process = psutil.Process()
            memory_usage = process.memory_info().rss / (1024 * 1024)  # Convert to MB
            self.benchmark_manager.log_event('server', 'Peak Memory Usage', memory_usage, unit='MB')

            # If we have test data, evaluate model metrics
            if self.x_test is not None and self._model_for_eval is not None:
                # We'll evaluate metrics after decryption in the high-level orchestrator
                # This is just placeholder to show where metrics would be collected
                pass

    def _aggregate_compiled_payloads(self, client_payloads, client_ids=None, global_model=None):
        """aggregate_and_update for a compiled aggregator (e.g. the built-in FedAvg).

        Takes (update, weight) pairs like the other aggregators. Rules reading
        client metrics need payloads and go through CrypTFed instead. A divisor
        from divide_at_decryption is left in pending_divisor for the decryptors.
        """
        if self.aggregator.metrics:
            raise ValueError(
                "This aggregation reads client metrics: run it through CrypTFed, which "
                "collects them from the clients' payloads."
            )
        updates, weights = zip(*client_payloads)
        ids = list(client_ids) if client_ids else [f"client_{i}" for i in range(len(updates))]
        program = self.aggregator.setup_program
        if global_model is not None and (program is None or program.uses_global_model):
            if self.use_fhe:
                global_model = self.fhe_manager.encrypt(self.fhe_manager.split_vector(global_model), "global_model")
            else:
                global_model = np.asarray(global_model, dtype=np.float64)
        self.aggregate_compiled(list(updates), list(weights), ids, [{} for _ in updates], global_model)

    def aggregate_compiled(
        self,
        models: List[Any],
        weights: List[float],
        client_ids: List[str],
        metrics: List[Dict[str, Any]],
        global_model: Any = None,
    ):
        """Run a compiled custom aggregation and make its result the global model."""
        if self.state_machine:
            if self.state_machine.current_state in (ServerState.BROADCASTING_MODEL, ServerState.IDLE):
                self.state_machine.transition_to(ServerState.RECEIVING_UPDATES)
            if self.state_machine.current_state == ServerState.RECEIVING_UPDATES:
                self.state_machine.transition_to(ServerState.AGGREGATING_UPDATES)

        refresh = None
        if self.use_fhe and self.threshold_channel is not None and self.key_holders:
            channel, holders, manager = self.threshold_channel, list(self.key_holders), self.fhe_manager
            refresh = lambda cts: channel.refresh(holders, cts, manager.joint_public_key)
        model, divisor = self.aggregator.run_round(
            models,
            weights,
            client_ids,
            metrics,
            global_model,
            self.model_size,
            self.fhe_manager if self.use_fhe else None,
            refresh=refresh,
        )

        if self.use_fhe:
            model_divisor, factor = self.aggregator.last_program.output_divisors(self.fhe_manager.quantization_scale)
            self.encrypted_global_model = model
            self.global_model_divisor = model_divisor
            self.pending_divisor = divisor
            self.pending_divisor_factor = factor
        else:
            vector = model / divisor if divisor is not None else model
            self.encrypted_global_model = self._reshape(vector)

        if self.state_machine:
            self.state_machine.transition_to(ServerState.MODEL_UPDATED)
            self.state_machine.transition_to(ServerState.IDLE)

    def _reshape(self, vector: np.ndarray) -> List[np.ndarray]:
        out, pos = [], 0
        for layer in self._model_template.get_weights():
            out.append(np.asarray(vector[pos : pos + layer.size]).reshape(layer.shape))
            pos += layer.size
        return out

    def get_public_context(self) -> Optional[dict]:
        """What clients need to encrypt: the context (and, single-key, the public key)."""
        if not self.use_fhe:
            return None
        if self.crypto_setting == "threshold":
            if not self.fhe_manager.cc:
                raise ValueError("CryptoContext not generated.")
            return {"cc": self.fhe_manager.cc}
        else:
            return self.fhe_manager.get_public_context()

    def export_benchmarks(self, filepath: str):
        """Write the benchmark log and its summaries (see BenchmarkManager.export_all)."""
        if self.benchmark_manager:
            return self.benchmark_manager.export_all(filepath)
        return {}
