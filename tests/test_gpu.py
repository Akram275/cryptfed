"""GPU evaluation of compiled CKKS aggregations (FIDESlib worker).

The tests that need a GPU run only when the worker is built (cryptfed/gpu/build.sh)
and a GPU is visible; CRYPTFED_TEST_GPU picks the device (default 0).
"""

import os
import random
import shutil
import subprocess

import numpy as np
import pytest

from conftest import make_clients, make_model
from cryptfed import CrypTFed
from cryptfed.compiler import aggregation, approx, clip, compile_aggregation, gpu, mean
from cryptfed.fhe.ckks_manager import CKKSManager

DEVICE = int(os.environ.get('CRYPTFED_TEST_GPU', '0'))


def _has_gpu():
    if not gpu.available() or shutil.which('nvidia-smi') is None:
        return False
    return subprocess.run(['nvidia-smi', '-i', str(DEVICE)], capture_output=True).returncode == 0


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs the GPU worker and a GPU")


@aggregation
def trust_fedavg(r, eta=0.5):
    g = r.global_model
    return g + eta * sum((1 - norm) * (c.model - g) for c, norm in ((c, mean(c.model)) for c in r.clients)) / len(
        r.clients
    )


@aggregation
def smooth_gate(r):
    return sum(approx(np.tanh, mean(c.model) * 4, domain=(-1, 1), degree=21) * c.model for c in r.clients)


@aggregation(value_bound=1.0)
def off_centre(r):
    # a Chebyshev series on an interval not centred on 0 (FIDESlib maps it wrongly)
    return approx(lambda t: t**-0.5, r.clients[0].model * 7 + 8.125, domain=(0.25, 16), degree=15)


@aggregation(value_bound=1.0)
def clipped(r):
    return sum(clip(c.model, -0.5, 0.5) for c in r.clients) / len(r.clients)


@aggregation(value_bound=1.0)
def median3(r):
    from cryptfed.compiler import median

    return median([c.model for c in r.clients])


def _bindings(n, P, seed=0, global_model=True):
    rng = np.random.default_rng(seed)
    b = {f'client{i}.model': rng.uniform(-0.9, 0.9, P) for i in range(n)}
    if global_model:
        b['global_model'] = rng.uniform(-0.9, 0.9, P)
    return b


def test_device_spelling():
    assert gpu.parse_device('cpu') is None and gpu.parse_device(None) is None
    assert gpu.parse_device('gpu') == 0 and gpu.parse_device('gpu:1') == 1
    with pytest.raises(ValueError, match="'cpu', 'gpu' or 'gpu:<index>'"):
        gpu.parse_device('cuda')


def test_missing_worker_is_reported(monkeypatch):
    from cryptfed.aggregators.compiled_aggregator import CompiledAggregator

    monkeypatch.setenv(gpu.ENV_WORKER, '/nonexistent/cryptfed_gpu_worker')
    with pytest.raises(RuntimeError, match="not built"):
        CompiledAggregator(median3).set_device('gpu')


@pytest.mark.parametrize("kwargs", [dict(fhe_scheme='bfv'), dict(aggregator_name='secure_krum')])
def test_gpu_needs_a_compiled_ckks_aggregation(kwargs, test_data):
    with pytest.raises(ValueError, match="under CKKS"):
        CrypTFed(
            model_fn=make_model,
            clients=make_clients(3),
            test_data=test_data,
            fhe_device='gpu',
            enable_benchmarking=False,
            **kwargs,
        )


@needs_gpu
@pytest.mark.parametrize("rule,P", [(trust_fedavg, 20000), (smooth_gate, 20000), (off_centre, 4096), (clipped, 1000)])
def test_gpu_matches_the_cpu(rule, P):
    n = 3
    b = _bindings(n, P, global_model=rule is trust_fedavg)
    probe = CKKSManager()
    probe.configure_ckks(1, ring_dim=None)
    prog = compile_aggregation(rule, n, P, ring_for_depth=probe.ring_dim_for_depth)
    m = CKKSManager()
    m.configure_ckks(prog.depth, ring_dim=None)
    m.generate_crypto_context_and_keys()
    enc = {k: m.encrypt(m.split_vector(v), 'x') for k, v in b.items()}
    backend = gpu.GPUBackend(DEVICE)
    try:
        model, _, stats = prog.run_encrypted(m.cc, m.slot_count, enc, backend=backend, public_key=m.keys.publicKey)
        again, _, _ = prog.run_encrypted(m.cc, m.slot_count, enc, backend=backend, public_key=m.keys.publicKey)
    finally:
        backend.close()
    cpu, _, cpu_stats = prog.run_encrypted(m.cc, m.slot_count, enc)
    out = m.join_chunks(m.decrypt(model), P)
    np.testing.assert_allclose(out, m.join_chunks(m.decrypt(cpu), P), atol=1e-6)
    np.testing.assert_allclose(m.join_chunks(m.decrypt(again), P), out, atol=1e-6)
    plain, _ = prog.run_plain(b)
    np.testing.assert_allclose(out, plain, atol=1e-5)
    assert stats['device'] == f'gpu:{DEVICE}'
    assert {k: stats[k] for k in ('ctct', 'ptct', 'sums', 'cheb')} == {
        k: cpu_stats[k] for k in ('ctct', 'ptct', 'sums', 'cheb')
    }


def _session(test_data, **kwargs):
    random.seed(0)
    orchestrator = CrypTFed(
        model_fn=make_model,
        clients=make_clients(3, deterministic_seed=1),
        test_data=test_data,
        num_rounds=1,
        enable_benchmarking=False,
        seed=0,
        **kwargs,
    )
    return orchestrator, orchestrator.run()


def _flat(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


@needs_gpu
@pytest.mark.parametrize("scheme", ['ckks', 'threshold_ckks'])
def test_built_in_fedavg_session_on_the_gpu(scheme, test_data):
    setting = dict(crypto_setting='threshold', threshold_parties=3) if 'threshold' in scheme else {}
    _, cpu = _session(test_data, fhe_scheme=scheme, **setting)
    orchestrator, on_gpu = _session(test_data, fhe_scheme=scheme, fhe_device=f'gpu:{DEVICE}', **setting)
    assert orchestrator.server.aggregator.last_stats['device'] == f'gpu:{DEVICE}'
    np.testing.assert_allclose(_flat(on_gpu), _flat(cpu), atol=1e-5)
    assert orchestrator.server.aggregator._gpu._worker is None  # stopped at the end of the run


@needs_gpu
def test_median_with_refreshes_on_the_gpu(test_data):
    _, plain = _session(test_data, use_fhe=False, custom_aggregation=median3)
    orchestrator, enc = _session(
        test_data,
        crypto_setting='threshold',
        threshold_parties=3,
        fhe_scheme='threshold_ckks',
        custom_aggregation=median3,
        fhe_device=f'gpu:{DEVICE}',
    )
    stats = orchestrator.server.aggregator.last_stats
    program = orchestrator.server.aggregator.last_program
    assert program.needs_refresh and stats['refresh'] == program.counts['refresh']
    assert stats['device'] == f'gpu:{DEVICE}'
    np.testing.assert_allclose(_flat(enc), _flat(plain), atol=1e-4)
