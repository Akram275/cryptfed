"""Bridge between a compiled custom aggregation (cryptfed.compiler) and the server."""

import functools
import logging
import math
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set


from .base_aggregator import BaseAggregator


class CompiledAggregator(BaseAggregator):
    """Runs an @aggregation rule homomorphically (CKKS, BFV or BGV, single-key or
    threshold) or with numpy in plaintext mode.

    Before the session, prepare() compiles the rule for the expected number of
    clients per round and sizes the context for it (CKKS: depth; BFV/BGV: depth,
    plaintext modulus, input precision and value bound). Every round the rule is
    compiled again with that round's plaintext values (sample counts, plaintext
    metrics), within the context, and executed.
    """

    supported_schemes = {"ckks", "threshold_ckks", "bfv", "threshold_bfv", "bgv", "threshold_bgv"}
    #: Plaintext-modulus bits reserved at setup (BFV/BGV), so that rounds whose
    #: sample counts and plaintext metrics differ from the setup's still fit:
    #: the input precision is chosen to fit with this reserve when possible.
    PLAINTEXT_MARGIN_BITS = 4
    #: BFV/BGV: the context is verified to decrypt the setup's program with this
    #: many bits of noise to spare; a round's program may use all but one of them.
    NOISE_MARGIN_BITS = 4
    #: Programs kept for reuse: a round whose clients, weights and plaintext
    #: metrics match an earlier round's reuses its program instead of
    #: compiling again (always the case with full participation and no
    #: plaintext metrics).
    PROGRAM_CACHE_SIZE = 8
    is_compiled = True

    def __init__(self, rule: Any, benchmark_manager: Any = None):
        super().__init__(benchmark_manager)
        from ..compiler import Aggregation

        if not isinstance(rule, Aggregation):
            raise TypeError(
                "custom_aggregation must be a function decorated with @aggregation "
                "(from cryptfed.compiler import aggregation)."
            )
        self.rule = rule
        # CompiledAggregation objects: the one that sized the context and the
        # one compiled for the last round.
        self.setup_program: Any = None
        self.last_program: Any = None
        self.last_stats: Dict[str, Any] = {}
        self._warned: Set[str] = set()
        self._programs: 'OrderedDict[Any, Any]' = OrderedDict()
        self.noise_budget: Optional[float] = None
        #: 'cpu', or 'gpu' / 'gpu:<index>' to evaluate CKKS programs with
        #: FIDESlib (see set_device and cryptfed.compiler.gpu).
        self.device = 'cpu'
        self._gpu: Any = None

    def set_device(self, device: str) -> None:
        """Evaluate CKKS programs on 'cpu' or on a GPU ('gpu', 'gpu:1', ...).

        The GPU path needs the FIDESlib worker (docs/gpu.md); BFV/BGV programs
        always run on the CPU.
        """
        from ..compiler import gpu

        index = gpu.parse_device(device)
        if index is not None and not gpu.available():
            raise RuntimeError(
                f"device={device!r} needs the GPU worker, which is not built: run cryptfed/gpu/build.sh "
                f"(see docs/gpu.md) or set {gpu.ENV_WORKER}."
            )
        self.close()
        self.device = device
        self._gpu = None if index is None else gpu.GPUBackend(index)

    def close(self) -> None:
        """Stop the GPU worker, if any (it also stops with the process)."""
        if self._gpu is not None:
            self._gpu.close()

    @property
    def requires_plaintext_updates(self) -> bool:
        return False

    @property
    def metrics(self) -> Dict[str, str]:
        """Client metrics the rule reads: name -> 'encrypted' or 'plain'."""
        return self.rule.metrics

    def aggregate(self, updates: List[Any], weights: List[float], **kwargs):
        raise TypeError("A compiled aggregation runs through CrypTFed's compiled path, not aggregate().")

    # ------------------------------------------------------------ setup
    def prepare(self, num_clients: int, model_size: int, fhe_manager: Any = None, weights=None):
        """Compile for the session and, under FHE, size the context for it.

        weights: representative sample counts of a round's clients (BFV/BGV size
        the plaintext modulus with them).
        """
        from ..compiler import CompilationError, compile_aggregation
        from ..compiler.integer import MAX_T_BITS

        if fhe_manager is None:
            # (in plaintext the depth does not matter: refreshes are free)
            program = compile_aggregation(self.rule, num_clients, model_size, weights=weights, refresh=True)
        elif hasattr(fhe_manager, 'configure_integer'):
            scheme = fhe_manager.SCHEME
            compile_setup = functools.partial(
                compile_aggregation,
                self.rule,
                num_clients,
                model_size,
                scheme=scheme,
                weights=weights,
                ring_for_depth=fhe_manager.ring_dim_for,
            )
            try:
                program = compile_setup(max_plaintext_bits=MAX_T_BITS[scheme] - self.PLAINTEXT_MARGIN_BITS)
            except CompilationError:
                program = compile_setup()
            depth, bits, margin = self._verified_integer_context(program, model_size, fhe_manager)
            fhe_manager.configure_integer(
                depth,
                plaintext_bits=bits,
                scale_bits=program.precision_bits,
                value_bound=self.rule.value_bound,
                sum_keys=program.uses_slot_sums,
            )
            assert program.plan is not None  # compiled for an integer scheme
            self.noise_budget = program.plan.noise_bits + margin - 1
            program.depth, program.ring_dim, program.plaintext_bits = depth, fhe_manager.ring_dim_for(depth, bits), bits
            program.notes.append(
                f"depth {depth} verified on a test context: exact with {margin} bits of " f"noise to spare"
            )
        else:
            fhe_manager.configure_ckks(mult_depth=1, ring_dim=None)
            program = compile_aggregation(
                self.rule,
                num_clients,
                model_size,
                weights=weights,
                ring_for_depth=fhe_manager.ring_dim_for_depth,
                refresh=self._can_refresh(fhe_manager),
            )
            fhe_manager.configure_ckks(mult_depth=max(1, program.context_depth), ring_dim=None)
        self.setup_program = program
        logging.getLogger(__name__).info("Compiled custom aggregation:\n" + program.explain())
        for note in program.notes:
            if note.startswith('WARNING'):
                self._warned.add(note)
                logging.getLogger(__name__).warning(f"Custom aggregation '{self.rule.name}': {note[9:]}")
        return program

    @staticmethod
    def _can_refresh(fhe_manager):
        """Threshold CKKS: the key holders can refresh ciphertexts interactively.
        Returns the number of partial shares per refresh (it sets a refresh's
        cost), else False."""
        from ..fhe.threshold_ckks_manager import ThresholdCKKSManager

        if not isinstance(fhe_manager, ThresholdCKKSManager):
            return False
        shares = getattr(fhe_manager, 'decryption_shares', None) or getattr(fhe_manager, 'threshold', 3)
        return max(2, int(shares))

    def _verified_integer_context(self, program, model_size, fhe_manager):
        """(depth, plaintext_bits, margin_bits): the smallest depth at which the
        program, run on worst-case inputs in a context with the session's
        parameters, decrypts exactly with margin_bits of noise to spare.

        BFV/BGV noise budgets follow OpenFHE's choice of moduli, which no simple
        formula predicts, so the noise model's estimate is only the upper end
        of the search."""
        from ..compiler import CompilationError
        from ..compiler.integer import MAX_T_BITS

        scheme, plan = fhe_manager.SCHEME, program.plan
        sums = any(op[0] == 'sum' for op in plan.ops)
        # Spare plaintext bits for later rounds, as many as OpenFHE accepts.
        bits = min(MAX_T_BITS[scheme], program.plaintext_bits + self.PLAINTEXT_MARGIN_BITS)
        first = max(1, plan.depth + (scheme == 'bgv'))
        while True:
            last = max(program.depth, plan.context_depth(bits, scheme)) + 2
            for depth in range(first, last + 1):
                try:
                    ring = fhe_manager.ring_dim_for(depth, bits)
                except ValueError:
                    continue
                chunks = math.ceil(model_size / ring)
                # The test runs at most 2 chunks; a slot sum over K chunks adds
                # them first, log2(K) more bits of noise.
                margin = self.NOISE_MARGIN_BITS + (math.ceil(math.log2(chunks)) - 1 if sums and chunks > 2 else 0)
                if fhe_manager.verify_noise(
                    plan, depth, bits, self.rule.value_bound, chunks=min(chunks, 2), margin_bits=margin
                ):
                    return depth, bits, margin
            if bits > program.plaintext_bits:
                bits -= 1  # e.g. threshold BGV accepts fewer bits at a given depth
                continue
            raise CompilationError(
                f"No {scheme.upper()} context up to depth {last} decrypts '{self.rule.name}' exactly "
                f"(plaintext modulus {bits} bits). Lower value_bound or precision_bits, or use CKKS."
            )

    # ------------------------------------------------------------ rounds
    def _program_for(self, num_clients: int, model_size: int, options: Dict[str, Any]):
        """The program for a round, compiled or reused. Returns (program, cached)."""
        from ..compiler import compile_aggregation

        key = _freeze((num_clients, model_size, options))
        program = self._programs.get(key)
        if program is not None:
            self._programs.move_to_end(key)
            return program, True
        program = compile_aggregation(self.rule, num_clients, model_size, **options)
        self._programs[key] = program
        if len(self._programs) > self.PROGRAM_CACHE_SIZE:
            self._programs.popitem(last=False)
        return program, False

    def run_round(
        self,
        models: List[Any],
        weights: List[float],
        client_ids: List[str],
        metrics: List[Dict[str, Any]],
        global_model: Any,
        model_size: int,
        fhe_manager: Any = None,
        refresh: Any = None,
    ):
        """Compile for this round and evaluate.

        models: per client, a list of ciphertext chunks (FHE) or a flat vector.
        metrics: per client, {name: value}; encrypted values are ciphertexts.
        global_model: ciphertext chunks / flat vector of the round's starting model,
            or None if the rule does not read it.
        Returns (model, divisor): ciphertext chunks and an encrypted scalar under
        FHE, a vector and a float in plaintext mode; divisor is None if the rule
        does not use divide_at_decryption. Under BFV/BGV the decrypted outputs
        still carry fixed-point scales: see CompiledAggregation.output_divisors.
        refresh: threshold CKKS, ciphertexts -> refreshed ciphertexts (one round
            with the key holders, see ThresholdChannel.refresh).
        """

        plain_values = [{k: float(v) for k, v in m.items() if self.metrics.get(k) == 'plain'} for m in metrics]
        start = time.time()
        options: Dict[str, Any] = dict(weights=weights, client_ids=client_ids, metric_values=plain_values)
        if fhe_manager is not None and hasattr(fhe_manager, 'configure_integer'):
            options.update(
                scheme=fhe_manager.SCHEME,
                context_depth=fhe_manager.mult_depth,
                ring_dim=fhe_manager.cc.GetRingDimension(),
                plaintext_bits=fhe_manager.plaintext_bits,
                precision_bits=fhe_manager.scale_bits,
                noise_budget_bits=self.noise_budget,
                pipeline=self.setup_program.pipeline if self.setup_program is not None else None,
            )
        elif fhe_manager is not None:
            options.update(
                context_depth=fhe_manager.mult_depth,
                ring_dim=fhe_manager.cc.GetRingDimension(),
                refresh=refresh is not None and self._can_refresh(fhe_manager),
            )
        else:
            options.update(refresh=True)
        program, cached = self._program_for(len(models), model_size, options)
        compile_time = time.time() - start
        self.last_program = program
        for note in program.notes:
            if note.startswith('WARNING') and note not in self._warned:
                self._warned.add(note)
                logging.getLogger(__name__).warning(f"Custom aggregation '{self.rule.name}': {note[9:]}")

        bindings = {}
        for i, model in enumerate(models):
            bindings[f'client{i}.model'] = model
            for name, kind in self.metrics.items():
                if kind == 'encrypted':
                    value = metrics[i][name]
                    bindings[f'client{i}.metric.{name}'] = value[0] if isinstance(value, (list, tuple)) else value
        if program.uses_global_model:
            bindings['global_model'] = global_model

        start = time.time()
        if fhe_manager is not None:
            backend = self._gpu if program.plan is None else None
            public_key = None
            if backend is not None:
                public_key = getattr(fhe_manager, 'joint_public_key', None) or fhe_manager.get_public_context()['pk']
            model, divisor, stats = program.run_encrypted(
                fhe_manager.cc,
                fhe_manager.slot_count,
                bindings,
                refresh=refresh,
                backend=backend,
                public_key=public_key,
            )
        else:
            model, divisor = program.run_plain(bindings)
            stats = {}
        eval_time = time.time() - start
        self.last_stats = dict(
            stats,
            compile_cached=cached,
            compile_seconds=compile_time,
            eval_seconds=eval_time,
            depth=program.depth,
            pipeline=program.pipeline,
        )
        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Aggregation Compile Time', compile_time)
            self.benchmark_manager.log_event('Server', 'Compiled Aggregation Time', eval_time)
            if stats.get('refresh'):
                self.benchmark_manager.log_event('Server', 'Refresh Time', stats['refresh_seconds'])
        return model, divisor


def _freeze(value: Any) -> Any:
    """A hashable copy of nested lists, tuples and dicts of plain values."""
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if hasattr(value, 'item'):  # numpy scalar
        return value.item()
    return value
