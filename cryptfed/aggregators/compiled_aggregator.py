"""Bridge between a compiled custom aggregation (cryptfed.compiler) and the server."""
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .base_aggregator import BaseAggregator


class CompiledAggregator(BaseAggregator):
    """Runs an @aggregation rule, homomorphically under CKKS or with numpy in plaintext mode.

    Before the session, prepare() compiles the rule for the expected number of
    clients per round and sizes the CKKS context for the depth it needs. Every
    round the rule is compiled again with that round's plaintext values (sample
    counts, plaintext metrics), within the context's depth, and executed.
    """
    supported_schemes = {"ckks", "threshold_ckks"}
    is_compiled = True

    def __init__(self, rule: Any, benchmark_manager: Any = None):
        super().__init__(benchmark_manager)
        from ..compiler import Aggregation
        if not isinstance(rule, Aggregation):
            raise TypeError("custom_aggregation must be a function decorated with @aggregation "
                            "(from cryptfed.compiler import aggregation).")
        self.rule = rule
        self.setup_program = None
        self.last_program = None
        self.last_stats: Dict[str, Any] = {}

    @property
    def requires_plaintext_updates(self) -> bool:
        return False

    @property
    def metrics(self) -> Dict[str, str]:
        return self.rule.metrics

    def aggregate(self, updates: List[Any], weights: List[float], **kwargs):
        raise TypeError("A compiled aggregation runs through CrypTFed's compiled path, not aggregate().")

    # ------------------------------------------------------------ setup
    def prepare(self, num_clients: int, model_size: int, fhe_manager: Any = None):
        """Compile for the session and, under FHE, size the CKKS context for it."""
        from ..compiler import compile_aggregation
        if fhe_manager is not None:
            fhe_manager.configure_ckks(mult_depth=1, ring_dim=None)
            program = compile_aggregation(self.rule, num_clients, model_size,
                                          ring_for_depth=fhe_manager.ring_dim_for_depth)
            fhe_manager.configure_ckks(mult_depth=max(1, program.depth), ring_dim=None)
        else:
            program = compile_aggregation(self.rule, num_clients, model_size)
        self.setup_program = program
        logging.getLogger(__name__).info("Compiled custom aggregation:\n" + program.explain())
        return program

    # ------------------------------------------------------------ rounds
    def run_round(self, models: List[Any], weights: List[float], client_ids: List[str],
                  metrics: List[Dict[str, Any]], global_model: Any, model_size: int,
                  fhe_manager: Any = None):
        """Compile for this round and evaluate.

        models: per client, a list of ciphertext chunks (FHE) or a flat vector.
        metrics: per client, {name: value}; encrypted values are ciphertexts.
        global_model: ciphertext chunks / flat vector of the round's starting model,
            or None if the rule does not read it.
        Returns (model, divisor): ciphertext chunks and an encrypted scalar under
        FHE, a vector and a float in plaintext mode; divisor is None if the rule
        does not use divide_at_decryption.
        """
        from ..compiler import compile_aggregation
        plain_values = [{k: float(v) for k, v in m.items() if self.metrics.get(k) == 'plain'} for m in metrics]
        start = time.time()
        if fhe_manager is not None:
            program = compile_aggregation(
                self.rule, len(models), model_size, weights=weights, client_ids=client_ids,
                metric_values=plain_values, context_depth=fhe_manager.mult_depth,
                ring_dim=fhe_manager.cc.GetRingDimension())
        else:
            program = compile_aggregation(self.rule, len(models), model_size, weights=weights,
                                          client_ids=client_ids, metric_values=plain_values)
        compile_time = time.time() - start
        self.last_program = program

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
            model, divisor, stats = program.run_encrypted(fhe_manager.cc, fhe_manager.slot_count, bindings)
        else:
            model, divisor = program.run_plain(bindings)
            stats = {}
        eval_time = time.time() - start
        self.last_stats = dict(stats, compile_seconds=compile_time, eval_seconds=eval_time,
                               depth=program.depth, pipeline=program.pipeline)
        if self.benchmark_manager:
            self.benchmark_manager.log_event('Server', 'Aggregation Compile Time', compile_time)
            self.benchmark_manager.log_event('Server', 'Compiled Aggregation Time', eval_time)
        return model, divisor
