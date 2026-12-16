"""CrypTFed: federated learning with homomorphically encrypted aggregation.

The entry point is the CrypTFed orchestrator, which runs a simulated
session between FederatedClient objects and a FederatedServer that only
ever sees ciphertexts. Custom aggregation rules are written with
cryptfed.compiler.aggregation and compiled for the chosen FHE scheme.

    from cryptfed import CrypTFed
    orchestrator = CrypTFed(model_fn, clients, (x_test, y_test), fhe_scheme="ckks")
    model = orchestrator.run()
"""

__version__ = "0.2.0"

import numpy as np
import time
from tqdm import tqdm
import contextlib
import io
import logging
import random
from .core.federated_server import FederatedServer
from .core.protocol_state import (
    ProtocolCoordinator,
    OrchestratorState,
    ClientState,
    StateTransitionError,
    ProtocolViolationError,
)


def configure_logging(level=logging.INFO):
    """Configure logging for the CrypTFed package.

    Args:
        level: The logging level to set. Can be logging.DEBUG, logging.INFO,
              logging.WARNING, logging.ERROR, or logging.CRITICAL
    """
    logging.basicConfig(
        level=level, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
    )
    # Set CrypTFed logger level
    logging.getLogger('cryptfed').setLevel(level)


from .core.federated_client import FederatedClient
from .core.client_pool import ClientPool
from .models import KerasModel, ModelAdapter, TorchModel, as_model
from typing import List, Callable, Tuple, Dict, Any, Optional

__all__ = [
    "CrypTFed",
    "FederatedClient",
    "FederatedServer",
    "OrchestratorState",
    "ClientState",
    "StateTransitionError",
    "ProtocolViolationError",
    "configure_logging",
    "TorchModel",
    "KerasModel",
    "ModelAdapter",
    "as_model",
]


class CrypTFed:
    """
    The main orchestrator for a CrypTFed federated learning simulation.

    It runs the setup, the training rounds and the decryptions. Decryptions
    are always performed by clients: in single-key mode by a client holding
    the shared secret key, in threshold mode by all key holders together.
    The server only holds public key material and never decrypts. The
    decrypted global model is given to the clients every round (they train
    on it), so it is not hidden from them.

    The protocol state machine is always enabled: it checks the order of
    protocol steps at runtime and records an audit trail.
    """

    def __init__(
        self,
        model_fn: Callable,
        clients: List[FederatedClient],
        test_data: Tuple[np.ndarray, np.ndarray],
        crypto_setting: str = "single_key",
        threshold_parties: int = 3,
        aggregator_name: str = "auto",
        aggregator_args: Optional[Dict] = None,
        use_fhe: bool = True,
        fhe_scheme: str = "ckks",
        num_rounds: int = 3,
        client_sampling_proportion: float = 1.0,
        enable_benchmarking: bool = True,
        benchmark_manager: Any = None,
        allow_individual_decryption: bool = False,
        custom_aggregation: Any = None,
        decryption_threshold: Optional[int] = None,
        threshold_sharing: str = "shamir",
        seed: Optional[int] = None,
        client_workers: int = 1,
        fhe_device: str = "cpu",
    ):
        """
        Args:
            model_fn: Builds a fresh model (called by the server, the clients
                and for evaluation): a compiled Keras model, a torch.nn.Module
                or a cryptfed.TorchModel (see cryptfed.models).
            clients: The FederatedClient objects taking part.
            test_data: (x_test, y_test) used to evaluate the global model after
                every round, or (None, None) to skip evaluation.
            crypto_setting: 'single_key' (one key pair shared by the clients)
                or 'threshold' (dealer-free key shared by threshold_parties
                key-holding clients).
            threshold_parties: Number of key holders in threshold mode.
            aggregator_name: A name from cryptfed.aggregators.aggregator_registry,
                or 'auto' for weighted FedAvg suited to the scheme.
            aggregator_args: Keyword arguments for the aggregator's constructor.
            use_fhe: False runs the same session without encryption (baseline).
            fhe_scheme: 'ckks', 'bfv', 'bgv' (single key) or 'threshold_ckks',
                'threshold_bfv', 'threshold_bgv'.
            num_rounds: Number of federated rounds.
            client_sampling_proportion: Fraction of the clients sampled each round.
            enable_benchmarking: Log timings, sizes and accuracy to a
                BenchmarkManager (orchestrator.server.benchmark_manager).
            benchmark_manager: Use this BenchmarkManager instead of a new one,
                e.g. one with custom metrics registered.
            allow_individual_decryption: Lets an aggregator that needs plaintext
                updates (median, Krum, FLAME, ...) run under FHE by decrypting
                every client update. Off by default because it defeats the
                purpose of encrypting them.

        custom_aggregation: a rule written with @aggregation (cryptfed.compiler).
            It is compiled into an optimised graph for the session's scheme and
            the context is sized for it; use it instead of aggregator_name.
            Works with every fhe_scheme (CKKS, BFV, BGV, single-key or
            threshold), or with use_fhe=False to run it in numpy.
        decryption_threshold: in threshold mode, how many of the
            threshold_parties key holders must take part in a decryption or a
            refresh (default: all of them). Any t key holders can then decrypt
            and any t-1 learn nothing. Set a key holder's `online` attribute
            to False to simulate a dropout.
        threshold_sharing: how the joint key is shared when t < n (see
            core/threshold_channel.py). 'shamir' (default): every key holder
            gets one Shamir share of the key (Mouchet et al.), and a
            decryption fuses t partial shares. 'replicated': C(n, t-1)
            additive shares, each held by n - t + 1 key holders, all fused at
            every decryption; it uses only OpenFHE's public API.
            seed: Seeds the orchestrator's own generator for client sampling.
                None draws it from Python's global random state when the
                orchestrator is built. Either way the sampling no longer
                depends on the clients, which reseed the global generators
                when they train with deterministic_seed.
            client_workers: Number of worker processes that train the
                sampled clients in parallel (1: one after the other in this
                process). Each worker keeps its clients' models and uses a
                share of OMP_NUM_THREADS. Encryption, attacks on updates and
                metrics stay in this process, and model_fn must be a
                module-level function so that workers can rebuild the models.
            fhe_device: 'cpu', or 'gpu' / 'gpu:<index>' to evaluate the
                aggregation on a GPU with FIDESlib (experimental, CKKS and
                compiled aggregations only; needs the GPU worker, see
                docs/gpu.md). Ignored with use_fhe=False.
        """

        self.model_fn = model_fn
        self.num_rounds = num_rounds
        self.clients = clients
        self.x_test, self.y_test = test_data
        self.client_sampling_proportion = client_sampling_proportion
        self._rng = random.Random(random.getrandbits(64) if seed is None else seed)
        if client_workers < 1:
            raise ValueError("client_workers must be at least 1.")
        self.client_workers = client_workers

        # Initialize protocol state machine (always enabled for proper protocol execution)
        self.protocol_coordinator = ProtocolCoordinator()
        self.state_machine = self.protocol_coordinator.register_orchestrator()
        logging.getLogger(__name__).info("Protocol state machine initialized")

        self.allow_individual_decryption = allow_individual_decryption

        self.server = FederatedServer(
            model_fn=model_fn,
            crypto_setting=crypto_setting,
            threshold_parties=threshold_parties,
            aggregator_name=aggregator_name,
            aggregator_args=aggregator_args,
            use_fhe=use_fhe,
            fhe_scheme=fhe_scheme,
            enable_benchmarking=enable_benchmarking,
            benchmark_manager=benchmark_manager,
            protocol_coordinator=self.protocol_coordinator,
            custom_aggregation=custom_aggregation,
            decryption_threshold=decryption_threshold,
            threshold_sharing=threshold_sharing,
            fhe_device=fhe_device,
        )
        self._check_aggregator_compatibility()

    @property
    def _template_weights(self) -> List[np.ndarray]:
        """The model's weight arrays, for their shapes (the server's template model)."""
        return self.server._model_template.get_weights()

    def _reshape_vector_to_model(self, flat_vector: np.ndarray) -> List[np.ndarray]:
        """Helper to reshape a flat vector into the model's layer structure."""
        current_pos = 0
        reshaped_weights = []
        for layer in self._template_weights:
            shape, size = layer.shape, layer.size
            reshaped_weights.append(flat_vector[current_pos : current_pos + size].reshape(shape))
            current_pos += size
        return reshaped_weights

    def _check_aggregator_compatibility(self):
        """Refuse to silently decrypt individual updates.

        An aggregator that needs plaintext updates (Krum, median, FLAME, ...)
        can only run under FHE if every client update is decrypted on its own,
        which removes the protection FHE is used for. This needs an explicit
        opt-in.
        """
        if not (self.server.use_fhe and self.server.aggregator.requires_plaintext_updates):
            return
        name = type(self.server.aggregator).__name__
        if not self.allow_individual_decryption:
            raise ValueError(
                f"Aggregator {name} needs plaintext updates, so with use_fhe=True every client "
                f"update would be decrypted individually. Use an FHE aggregator, set use_fhe=False, "
                f"or pass allow_individual_decryption=True to accept that the decryptors see each update."
            )
        logging.getLogger(__name__).warning(
            f"allow_individual_decryption=True: every client update is decrypted before {name} runs; "
            f"FHE only protects updates in transit to the server."
        )

    def _apply_server_update(self, previous_vector: np.ndarray):
        """Run the aggregator's optional server-side optimizer step.

        Aggregators with a `server_update(aggregated, previous)` method (server
        momentum, for instance) need the aggregated model in the clear. It is
        decrypted by the decryption parties, who receive the new global model
        in the next round anyway, updated, and re-encrypted under the public
        key; the server itself never sees it.
        """
        server_update = getattr(self.server.aggregator, 'server_update', None)
        if not callable(server_update):
            return
        aggregated = np.concatenate([w.ravel() for w in self._decrypt_global_weights()])
        self.server.encrypt_and_set_model(server_update(aggregated, np.asarray(previous_vector, dtype=np.float64)))

    def _decrypt_values(self, ciphertexts: List[Any]) -> List[np.ndarray]:
        """Decryption service for interactive aggregators: the decryption parties
        decrypt individual ciphertexts (e.g. SecureKrum's pairwise distances)."""
        parties = self._decryption_parties()
        if self.server.crypto_setting == "threshold":
            channel, manager = self.server.threshold_channel, self.server.fhe_manager
            assert channel is not None  # created with the threshold keys
            return [
                manager.merge_decryption_shares(channel.collect_decryption_shares(parties, ct)) for ct in ciphertexts
            ]
        return [parties[0].encryption_service.decrypt_raw(ct) for ct in ciphertexts]

    def _decryption_parties(self) -> List[FederatedClient]:
        """Clients able to decrypt: a key-sharing client (single key) or the key
        holders (threshold: the channel uses the online ones, `threshold` of them
        at least)."""
        if self.server.crypto_setting == "threshold":
            return list(self.server.key_holders)
        return [self.clients[0]]

    def _decrypt_and_reconstruct(
        self,
        encrypted_model: List[Any],
        clients_for_decryption: Optional[List[FederatedClient]] = None,
        divisor: float = 1.0,
    ) -> np.ndarray:
        """
        The main decryption and reconstruction entry point, managed by the orchestrator.

        Decryption is always done by clients: one key-sharing client in
        single-key mode, every key holder in threshold mode. `divisor`
        normalises results the server could not divide homomorphically (see
        FederatedServer.global_model_divisor).
        """
        if clients_for_decryption is None:
            clients_for_decryption = self._decryption_parties()

        decryption_start = time.time()
        if self.server.crypto_setting == "single_key":
            decrypted_padded_chunks = clients_for_decryption[0].decrypt_model_chunks(encrypted_model)
        else:
            channel = self.server.threshold_channel
            manager = self.server.fhe_manager
            assert channel is not None  # created with the threshold keys
            decrypted_padded_chunks = [
                manager.merge_decryption_shares(channel.collect_decryption_shares(clients_for_decryption, chunk))
                for chunk in encrypted_model
            ]

        model_vec_len = sum(w.size for w in self._template_weights)
        plaintext_result = self.server.fhe_manager.join_chunks(decrypted_padded_chunks, model_vec_len)
        if self.server.benchmark_manager:
            # Every decryption of a model: by one client (single key) or by all
            # key holders and the share merge (threshold).
            self.server.benchmark_manager.log_event(
                'Decryption', 'Decryption Time', time.time() - decryption_start, unit='seconds'
            )

        return plaintext_result / divisor

    def _decrypt_global_weights(self) -> List[np.ndarray]:
        """Decrypt (if needed) and reshape the server's current global model."""
        global_model = self.server.get_encrypted_global_model()
        if self.server.use_fhe:
            vector = self._decrypt_and_reconstruct(global_model, divisor=self.server.global_model_divisor)
        else:
            vector = np.concatenate([w.flatten() for w in global_model])
        return self._reshape_vector_to_model(vector)

    def setup_session(self):
        """Key generation, client connection and initial model encryption.

        Called by run(); exposed so that a session can be inspected or driven
        step by step (for example in tests).
        """
        logger = logging.getLogger(__name__)

        # State: UNINITIALIZED -> INITIALIZING
        if self.state_machine:
            self.state_machine.transition_to(
                OrchestratorState.INITIALIZING, {"num_clients": len(self.clients), "num_rounds": self.num_rounds}
            )

        logger.info("Initializing federated session...")
        if self._is_compiled:
            # The FHE context must be sized for the rule before any key exists.
            # Sample counts of a demanding round: the largest clients (the
            # largest total) with the smallest one (the smallest weight w / W,
            # which needs the most precision under BFV/BGV).
            k = self._clients_per_round()
            counts = sorted((float(c.weight) for c in self.clients), reverse=True)
            weights = counts[:k] if k >= len(counts) else counts[: k - 1] + [counts[-1]]
            self.server.prepare_compiled_aggregation(k, weights)
        keygen_start = time.time()
        self.server.init_session(self.clients)
        if self.server.benchmark_manager and self.server.use_fhe:
            # Context and keys; in threshold mode the multiparty key generation
            # rounds between the key holders.
            self.server.benchmark_manager.log_event(
                'Session', 'Key Generation Time', time.time() - keygen_start, unit='seconds'
            )
        public_context = self.server.get_public_context()

        logger.info("Connecting clients to server...")
        # Clients encrypt with the server's public material. In single-key mode
        # they also share the secret key generated by the first client, which
        # never reaches the server.
        client_fhe_manager = None
        if self.server.use_fhe:
            client_fhe_manager = self.server.fhe_manager
            if self.server.crypto_setting == "single_key":
                client_fhe_manager = self.clients[0].encryption_service
        for client in self.clients:
            # Register client in protocol coordinator BEFORE connecting
            if self.protocol_coordinator:
                client.state_machine = self.protocol_coordinator.register_client(client.client_id)

            client.connect_to_server(public_context, client_fhe_manager)
            # Aggregators that need a specific local objective (FedProx) say so here.
            if callable(getattr(self.server.aggregator, 'client_config', None)):
                client.apply_training_config(self.server.aggregator.client_config())
            # Ensure clients can log benchmarks even in plaintext mode by exposing the server's manager
            if self.server.benchmark_manager:
                client.benchmark_manager = self.server.benchmark_manager

        logger.info("Initializing global model...")
        self.server.initialize_encrypted_global_model()

        # State: INITIALIZING -> SESSION_READY
        if self.state_machine:
            self.state_machine.transition_to(
                OrchestratorState.SESSION_READY, {"crypto_setting": self.server.crypto_setting}
            )

    @property
    def _is_compiled(self) -> bool:
        return getattr(self.server.aggregator, 'is_compiled', False)

    def _clients_per_round(self) -> int:
        return max(1, int(len(self.clients) * self.client_sampling_proportion))

    def _aggregate_compiled(
        self, client_payloads: List[Any], client_ids: List[str], plaintext_vector: np.ndarray, is_payload_mode: bool
    ):
        """Collect the round's inputs and run the compiled custom aggregation.

        The encrypted global model the rule reads is the model the clients
        started from, freshly encrypted under the public key: it is known to the
        decryption parties (it was just broadcast), and the server's stored copy
        has used up its levels in the previous aggregation.
        """
        aggregator = self.server.aggregator
        declared = aggregator.metrics
        models, weights, metrics = [], [], []
        for payload, client_id in zip(client_payloads, client_ids):
            if is_payload_mode:
                models.append(payload.get_item("model_update").data)
                weights.append(payload.weight)
                values = {}
                for name, kind in declared.items():
                    item = payload.get_item(name)
                    if item is None:
                        raise ValueError(
                            f"Client {client_id} did not send the metric '{name}' the aggregation "
                            f"reads (send it with FederatedClient(custom_metrics_fn=...))."
                        )
                    if (kind == 'encrypted') != bool(item.is_encrypted) and self.server.use_fhe:
                        raise ValueError(
                            f"Metric '{name}' is declared {kind} but client {client_id} sent it "
                            f"{'encrypted' if item.is_encrypted else 'in plaintext'} (see "
                            f"FederatedClient.add_payload_item_config)."
                        )
                    values[name] = item.data
                metrics.append(values)
            else:
                if declared:
                    raise ValueError(
                        "The aggregation reads client metrics: create the clients with "
                        "use_payload_mode=True and a custom_metrics_fn."
                    )
                model, weight = payload
                models.append(model)
                weights.append(weight)
                metrics.append({})

        global_model = None
        if aggregator.setup_program is not None and aggregator.setup_program.uses_global_model:
            if self.server.use_fhe:
                manager = self.server.fhe_manager
                global_model = manager.encrypt(manager.split_vector(plaintext_vector), "global_model")
            else:
                global_model = np.asarray(plaintext_vector, dtype=np.float64)
        if not self.server.use_fhe:
            # Plaintext metrics may hold plaintext encrypted-declared values here.
            metrics = [{k: float(np.ravel(v)[0]) for k, v in m.items()} for m in metrics]

        self.server.aggregate_compiled(models, weights, client_ids, metrics, global_model)

        if self.server.pending_divisor is not None:
            value = float(np.ravel(self._decrypt_values([self.server.pending_divisor])[0])[0])
            if abs(value) < 1e-12:
                raise ZeroDivisionError("The aggregation's divide_at_decryption denominator decrypted to 0.")
            self.server.global_model_divisor = value * self.server.pending_divisor_factor
            self.server.pending_divisor = None

    def run(self):
        """Executes the entire federated learning simulation with a single static tqdm bar."""
        logger = logging.getLogger(__name__)
        self.setup_session()

        n_clients = len(self.clients)
        avg_clients_per_round = int(n_clients * self.client_sampling_proportion)
        total_steps = self.num_rounds * (avg_clients_per_round + 1)  # clients + aggregation

        with contextlib.ExitStack() as stack, tqdm(total=total_steps, desc="Federated Training", ncols=100) as pbar:
            pool = None
            if hasattr(self.server.aggregator, 'close'):
                stack.callback(self.server.aggregator.close)  # stops a GPU worker
            if self.client_workers > 1:
                pool = stack.enter_context(ClientPool(self.clients, min(self.client_workers, n_clients)))
            for r in range(self.num_rounds):
                round_num = r + 1

                # State: SESSION_READY/ROUND_COMPLETE -> ROUND_STARTING
                if self.state_machine:
                    self.state_machine.transition_to(OrchestratorState.ROUND_STARTING, {"round": round_num})

                if self.server.benchmark_manager:
                    self.server.benchmark_manager.set_round(round_num)
                round_start = time.time()

                # --- Client Sampling ---
                num_participating_clients = max(1, int(n_clients * self.client_sampling_proportion))
                participating_clients = self._rng.sample(self.clients, num_participating_clients)
                logger.info(f"Round {round_num}: Sampled {len(participating_clients)} of {n_clients} clients.")
                # ---------------------

                # State: ROUND_STARTING -> DISTRIBUTING_MODEL
                if self.state_machine:
                    self.state_machine.transition_to(
                        OrchestratorState.DISTRIBUTING_MODEL, {"num_participating": len(participating_clients)}
                    )

                pbar.set_postfix_str(" Redistribute model")
                encrypted_model = self.server.get_encrypted_global_model(for_broadcast=True)

                if self.server.use_fhe:
                    plaintext_vector = self._decrypt_and_reconstruct(
                        encrypted_model, divisor=self.server.global_model_divisor
                    )
                else:
                    plaintext_vector = np.concatenate([w.flatten() for w in encrypted_model])
                plaintext_weights = self._reshape_vector_to_model(plaintext_vector)

                # State: DISTRIBUTING_MODEL -> WAITING_FOR_CLIENTS
                if self.state_machine:
                    self.state_machine.transition_to(
                        OrchestratorState.WAITING_FOR_CLIENTS,
                        {"sampled_clients": [c.client_id for c in participating_clients]},
                    )

                client_payloads = []

                # Local training, in the worker processes if any
                trained = pool.train(participating_clients, plaintext_weights) if pool is not None else {}

                # Capture and silence prints inside client training
                for client_idx, client in enumerate(participating_clients, start=1):
                    # Cache previous weights to help in metrics calculation (e.g. L2 norm)
                    client._prev_global_weights = plaintext_weights
                    with contextlib.redirect_stdout(io.StringIO()):
                        payload = client.execute_training_round(
                            plaintext_weights, trained=trained.get(client.client_id)
                        )
                    client_payloads.append(payload)
                    pbar.update(1)
                    pbar.set_postfix_str(
                        f"Round {round_num}/{self.num_rounds} - Client {client_idx}/{num_participating_clients}"
                    )

                round_client_ids = [c.client_id for c in participating_clients]

                # Detect payload mode: check if first payload is a ClientPayload object
                from .core.payload import ClientPayload

                is_payload_mode = isinstance(client_payloads[0], ClientPayload)

                # State: WAITING_FOR_CLIENTS -> COLLECTING_UPDATES
                if self.state_machine:
                    self.state_machine.transition_to(
                        OrchestratorState.COLLECTING_UPDATES, {"num_updates": len(client_payloads)}
                    )

                # Aggregation phase
                start = time.time()

                # State: COLLECTING_UPDATES -> AGGREGATING
                if self.state_machine:
                    self.state_machine.transition_to(
                        OrchestratorState.AGGREGATING, {"aggregator": self.server.aggregator.__class__.__name__}
                    )

                if self._is_compiled:
                    pbar.set_postfix_str(f"Round {round_num}/{self.num_rounds} - Compiled aggregation")
                    self._aggregate_compiled(client_payloads, round_client_ids, plaintext_vector, is_payload_mode)
                elif self.server.use_fhe:
                    if self.server.aggregator.requires_plaintext_updates:
                        # SCENARIO A: FHE is ON, but aggregator needs plaintext (e.g., TrimmedMean).
                        # Only reachable with allow_individual_decryption=True.
                        pbar.set_postfix_str(f"Round {round_num}/{self.num_rounds} - Decrypting for Aggregation")

                        plaintext_updates = []
                        weights = []

                        for payload in client_payloads:
                            if is_payload_mode:
                                encrypted_update = payload.get_item("model_update").data
                                weight = payload.weight
                            else:
                                encrypted_update, weight = payload

                            decrypted_vector = self._decrypt_and_reconstruct(encrypted_update)
                            plaintext_updates.append(decrypted_vector)
                            weights.append(weight)

                        pbar.set_postfix_str(f"Round {round_num}/{self.num_rounds} - Plaintext Aggregation")
                        new_model_vector = self.server.aggregator.aggregate(
                            plaintext_updates, weights, client_ids=round_client_ids, global_model=plaintext_vector
                        )

                        self.server.encrypt_and_set_model(new_model_vector)
                    else:
                        # SCENARIO B: FHE is ON, and aggregation is homomorphic
                        if is_payload_mode:
                            client_payloads = [(p.get_item("model_update").data, p.weight) for p in client_payloads]
                        self.server.aggregate_and_update(
                            client_payloads, round_client_ids, plaintext_vector, decrypt_fn=self._decrypt_values
                        )
                else:
                    # SCENARIO C: FHE is OFF, aggregation is on plaintext updates
                    if is_payload_mode:
                        client_payloads = [(p.get_item("model_update").data, p.weight) for p in client_payloads]
                    self.server.aggregate_and_update(client_payloads, round_client_ids, plaintext_vector)

                self._apply_server_update(plaintext_vector)

                end = time.time()
                if self.server.benchmark_manager:
                    # The same measure for every aggregator (each also logs its own).
                    self.server.benchmark_manager.log_event(
                        'Server', 'Round Aggregation Time', end - start, unit='seconds'
                    )
                    # Broadcast, local training, encryption and aggregation
                    # (the test-set evaluation below is not part of a round).
                    self.server.benchmark_manager.log_event('Session', 'Round Time', end - round_start, unit='seconds')
                pbar.update(1)
                pbar.set_postfix_str(f"Round {round_num}/{self.num_rounds} - Aggregation {end - start:.4f}s")

                # State: AGGREGATING -> DECRYPTING_MODEL (if FHE) or EVALUATING (if plaintext)
                if self.state_machine:
                    if self.server.use_fhe:
                        self.state_machine.transition_to(OrchestratorState.DECRYPTING_MODEL)
                    else:
                        self.state_machine.transition_to(OrchestratorState.EVALUATING)

                # Arguments offered to custom metrics registered with trigger
                # 'round_end' (see BenchmarkManager.register_metric).
                round_context = {'round_num': round_num, 'clients': participating_clients}

                # Evaluate model after each round if test data is available
                if self.x_test is not None and self.y_test is not None:
                    # State: DECRYPTING_MODEL -> EVALUATING (if was in decrypt state)
                    if self.state_machine and self.state_machine.current_state == OrchestratorState.DECRYPTING_MODEL:
                        self.state_machine.transition_to(OrchestratorState.EVALUATING)

                    # Get the updated model weights AFTER aggregation
                    eval_plaintext_weights = self._decrypt_global_weights()

                    eval_net = as_model(self.model_fn())
                    eval_net.set_weights(eval_plaintext_weights)
                    eval_model = eval_net.original
                    loss, metric_value = eval_net.evaluate(self.x_test, self.y_test)

                    # Use generic term since it could be accuracy, MAE, etc.
                    accuracy = metric_value

                    if self.server.benchmark_manager:
                        self.server.benchmark_manager.log_event(
                            'Evaluation', 'Model Accuracy', accuracy * 100, unit='%'
                        )
                        self.server.benchmark_manager.log_event('Evaluation', 'Model Loss', loss, unit='loss')

                    logger.info(f"Round {round_num} - Test Accuracy: {accuracy:.4f}, Loss: {loss:.4f}")
                    round_context.update(model=eval_model, weights=eval_plaintext_weights, accuracy=accuracy, loss=loss)

                # The global model is only decrypted when there is test data,
                # so metrics needing 'model' or 'weights' are skipped otherwise.
                if self.server.benchmark_manager:
                    self.server.benchmark_manager.evaluate_custom_metrics('round_end', **round_context)

                # State: EVALUATING -> ROUND_COMPLETE
                if self.state_machine:
                    self.state_machine.transition_to(
                        OrchestratorState.ROUND_COMPLETE, {"round": round_num, "total_rounds": self.num_rounds}
                    )

                # Transition all participating clients back to IDLE for next round
                for client in participating_clients:
                    if hasattr(client, 'state_machine') and client.state_machine:
                        if client.state_machine.current_state == ClientState.WAITING:
                            client.state_machine.transition_to(ClientState.IDLE)

        # State: ROUND_COMPLETE -> TRAINING_COMPLETE
        if self.state_machine:
            self.state_machine.transition_to(OrchestratorState.TRAINING_COMPLETE, {"total_rounds": self.num_rounds})

        logger.info("\nFederated training finished.")
        # Return the model produced by the last aggregation, not the model that
        # was broadcast at the start of the last round.
        final_net = as_model(self.model_fn())
        final_weights = self._decrypt_global_weights()
        final_net.set_weights(final_weights)
        final_model = final_net.original
        if self.server.benchmark_manager:
            self.server.benchmark_manager.evaluate_custom_metrics(
                'experiment_end', round_num=self.num_rounds, model=final_model, weights=final_weights
            )
        return final_model

    def evaluate_and_export(self, filename: str):
        """Evaluate the final global model and write the benchmark CSV files.

        Besides filename (one row per logged event), this writes
        <name>_summary.csv (statistics per metric) and <name>_rounds.csv
        (one row per round).
        """
        logger = logging.getLogger(__name__)
        logger.info("\n--- Evaluating final global model on the test set ---")
        final_net = as_model(self.model_fn())
        final_net.set_weights(self._decrypt_global_weights())

        loss, accuracy = final_net.evaluate(self.x_test, self.y_test)
        logger.info(f"Final Global Model Accuracy: {accuracy:.4f}")

        if self.server.benchmark_manager:
            # Same unit as the per-round 'Model Accuracy'.
            self.server.benchmark_manager.log_event('Evaluation', 'Final Accuracy', accuracy * 100, unit='%')
            written = self.server.export_benchmarks(filepath=filename)
            logger.info("Benchmark data saved to " + ", ".join(str(p) for p in written.values()))

    def get_slot_size(self):
        """Get the slot size of the FHE scheme being used.

        Returns:
            int: The slot count/size of the FHE scheme, or None if not using FHE
        """
        if self.server.use_fhe and hasattr(self.server, 'fhe_manager'):
            return self.server.fhe_manager.slot_count
        return None
