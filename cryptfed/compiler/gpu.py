"""Run compiled CKKS aggregations on a GPU with FIDESlib (experimental).

The graph is evaluated by a separate worker process (cryptfed/gpu/worker.cu,
built against FIDESlib; see docs/gpu.md), because FIDESlib ships its own
OpenFHE build, which cannot share a process with the pip one. The worker reads
the context, public key and evaluation keys once per context, keeps every value
of the graph on the GPU, and hands back only the outputs and the ciphertexts
that go to the key holders for a refresh. Both sides exchange OpenFHE's binary
serialization through files in a temporary folder (in /dev/shm when it exists).

Only CKKS programs run here; BFV/BGV programs stay on the CPU.
"""

import os
import shutil
import subprocess
import tempfile
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .ir import refresh_layers

ENV_WORKER = 'CRYPTFED_GPU_WORKER'


def worker_path() -> str:
    """The worker binary: $CRYPTFED_GPU_WORKER, or the one ./build.sh puts in the package."""
    path = os.environ.get(ENV_WORKER) or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'gpu', 'build', 'cryptfed_gpu_worker'
    )
    return path


def available() -> bool:
    """True if the GPU worker has been built (see docs/gpu.md)."""
    return os.access(worker_path(), os.X_OK)


def parse_device(device: Optional[str]) -> Optional[int]:
    """'cpu' or None -> None, 'gpu' -> 0, 'gpu:1' -> 1."""
    if device is None or device == 'cpu':
        return None
    if device == 'gpu':
        return 0
    if isinstance(device, str) and device.startswith('gpu:') and device[4:].isdigit():
        return int(device[4:])
    raise ValueError(f"device must be 'cpu', 'gpu' or 'gpu:<index>', got {device!r}.")


def _raw(ct):
    return getattr(ct, 'data', ct)


class _Worker:
    """One worker process holding one CKKS context."""

    def __init__(self, device: int, cc: Any, public_key: Any, slot_count: int):
        import openfhe

        path = worker_path()
        if not os.access(path, os.X_OK):
            raise RuntimeError(
                f"The GPU worker is not built ({path} is missing). Build it with "
                "cryptfed/gpu/build.sh (see docs/gpu.md) or set " + ENV_WORKER + "."
            )
        base = '/dev/shm' if os.access('/dev/shm', os.W_OK) else None
        self.dir = tempfile.mkdtemp(prefix='cryptfed-gpu-', dir=base)
        self._cleanup = weakref.finalize(self, shutil.rmtree, self.dir, True)
        ok = (
            openfhe.SerializeToFile(f'{self.dir}/cc.bin', cc, openfhe.BINARY)
            and openfhe.SerializeToFile(f'{self.dir}/pk.bin', public_key, openfhe.BINARY)
            and cc.SerializeEvalMultKey(f'{self.dir}/mult.bin', openfhe.BINARY)
            and cc.SerializeEvalAutomorphismKey(f'{self.dir}/auto.bin', openfhe.BINARY)
        )
        if not ok:
            raise RuntimeError("Could not serialize the CKKS context and keys for the GPU worker.")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
        self.log = open(f'{self.dir}/worker.log', 'w+')
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, env=env
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.stdin, self.stdout = self.proc.stdin, self.proc.stdout
        self._lock = threading.Lock()
        self.cc = cc
        self.slot_count = slot_count
        self.counter = 0
        self.call([f'context {self.dir} {slot_count} 0'])

    def call(self, lines: List[str]) -> None:
        """Send commands; raise on the first error the answering ones report."""
        answering = sum(1 for line in lines if line.split(' ', 1)[0] in ('context', 'sync', 'save'))
        with self._lock:
            try:
                self.stdin.write('\n'.join(lines) + '\n')
                self.stdin.flush()
            except BrokenPipeError:
                raise RuntimeError("The GPU worker exited: " + self._log_tail()) from None
            error = None
            for _ in range(answering):
                reply = self.stdout.readline()
                if not reply:
                    raise RuntimeError("The GPU worker exited: " + self._log_tail())
                if reply.startswith('err') and error is None:
                    error = reply[4:].strip()
        if error:
            raise RuntimeError(f"GPU worker: {error}")

    def _log_tail(self) -> str:
        self.log.flush()
        self.log.seek(0)
        text = self.log.read().strip().splitlines()
        return ' | '.join(text[-5:]) or f"exit code {self.proc.poll()}"

    def file(self, stem: str) -> str:
        self.counter += 1
        return f'{self.dir}/{stem}{self.counter}'

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.stdin.write('quit\n')
                self.stdin.flush()
                self.proc.wait(timeout=30)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.proc.kill()
        self.log.close()
        self._cleanup()


class GPUBackend:
    """Evaluates compiled CKKS graphs on one GPU; keeps a worker per context."""

    def __init__(self, device: int = 0):
        self.device = device
        self._worker: Optional[_Worker] = None
        self._key: Any = None

    def _worker_for(self, cc: Any, public_key: Any, slot_count: int) -> _Worker:
        key = (id(cc), id(public_key), slot_count)
        if self._worker is None or self._key != key:
            self.close()
            self._worker = _Worker(self.device, cc, public_key, slot_count)
            self._key = key
        return self._worker

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
            self._key = None

    def execute(
        self,
        G,
        roots: Tuple[int, ...],
        bindings: Dict[str, Any],
        cc: Any,
        public_key: Any,
        slot_count: int,
        refresh: Optional[Callable[[List[Any]], List[Any]]] = None,
    ):
        """Same contract as runtime.execute, on the GPU. Returns (outputs, stats)."""
        import openfhe

        t_start = time.perf_counter()
        w = self._worker_for(cc, public_key, slot_count)
        stats: Dict[str, Any] = dict(
            ctct=0, ptct=0, relin=0, sums=0, cheb=0, refresh=0, refresh_rounds=0, refresh_seconds=0.0, seconds=0.0
        )
        stats.update(device=f'gpu:{self.device}', transfer_seconds=0.0)
        cmds: List[str] = []
        val: Dict[int, Any] = {}  # node -> ('c', float) | ('s', id) | ('v', [id])
        refs: Dict[int, int] = {}  # worker id -> live nodes holding it
        vec_ids: Dict[Any, int] = {}
        next_id = [0]

        def new_id() -> int:
            next_id[0] += 1
            return next_id[0]

        def hold(v):
            for i in ids(v):
                refs[i] = refs.get(i, 0) + 1
            return v

        def ids(v):
            return [] if v[0] == 'c' else (v[1] if v[0] == 'v' else [v[1]])

        def release(v):
            for i in ids(v):
                refs[i] -= 1
                if refs[i] == 0:
                    del refs[i]
                    cmds.append(f'free {i}')

        def num(x: float) -> str:
            return repr(float(x))

        def unary(fmt, a):
            def one(i):
                d = new_id()
                cmds.append(fmt.format(d=d, a=i))
                return d

            return ('v', [one(i) for i in a[1]]) if a[0] == 'v' else ('s', one(a[1]))

        def binary(op, a, b):
            if a[0] == 'v' or b[0] == 'v':
                k = len(a[1]) if a[0] == 'v' else len(b[1])
                xs = a[1] if a[0] == 'v' else [a[1]] * k
                ys = b[1] if b[0] == 'v' else [b[1]] * k
                out = []
                for x, y in zip(xs, ys):
                    d = new_id()
                    cmds.append(f'{op} {d} {x} {y}')
                    out.append(d)
                return ('v', out)
            d = new_id()
            cmds.append(f'{op} {d} {a[1]} {b[1]}')
            return ('s', d)

        def vector(key, values) -> int:
            if key not in vec_ids:
                i = new_id()
                path = w.file('vec')
                np.asarray(values, dtype='<f8').tofile(path)
                cmds.append(f'vec {i} {path}')
                vec_ids[key] = i
            return vec_ids[key]

        def onehot(g) -> int:
            v = np.zeros(slot_count)
            v[g] = 1.0
            return vector(('onehot', g), v)

        def slot_sum(src: int) -> int:
            d = new_id()
            cmds.append(f'sum {d} {src} {slot_count}')
            return d

        def load(ct) -> int:
            i = new_id()
            path = w.file('in')
            t = time.perf_counter()
            if not openfhe.SerializeToFile(path, _raw(ct), openfhe.BINARY):
                raise RuntimeError("Could not serialize a ciphertext for the GPU worker.")
            stats['transfer_seconds'] += time.perf_counter() - t
            cmds.append(f'load {i} {path}')
            return i

        def fetch(worker_ids: List[int]) -> List[Any]:
            paths = [w.file('out') for _ in worker_ids]
            cmds.extend(f'save {i} {p}' for i, p in zip(worker_ids, paths))
            w.call(cmds)
            cmds.clear()
            t = time.perf_counter()
            out = []
            for p in paths:
                ct, ok = openfhe.DeserializeCiphertext(p, openfhe.BINARY)
                if not ok:
                    raise RuntimeError("Could not read a ciphertext the GPU worker wrote.")
                os.remove(p)
                out.append(ct)
            stats['transfer_seconds'] += time.perf_counter() - t
            return out

        def run_refreshes(nodes):
            group, where = [], []
            for n in nodes:
                v = val[G.args(n)[0]]
                where.append((n, v[0], len(group), len(ids(v))))
                group += ids(v)
            cts = fetch(group)
            t = time.perf_counter()
            fresh = refresh(cts)
            stats['refresh_seconds'] += time.perf_counter() - t
            stats['refresh'] += len(cts)
            stats['refresh_rounds'] += 1
            loaded = [load(c) for c in fresh]
            for n, kind, i, k in where:
                val[n] = hold(('v', loaded[i : i + k]) if kind == 'v' else ('s', loaded[i]))

        topo = G.topo(roots)
        layer = refresh_layers(G, roots)
        if any(G.op(n) == 'refresh' for n in topo) and refresh is None:
            raise RuntimeError(
                "This program refreshes ciphertexts, which needs the threshold key holders "
                "(threshold CKKS); no refresh function was given."
            )
        index = {n: i for i, n in enumerate(topo)}
        order = sorted(topo, key=lambda n: (layer[n], G.op(n) != 'refresh', index[n]))
        position = {n: i for i, n in enumerate(order)}
        last_use: Dict[int, int] = {}
        for n in order:
            for a in G.args(n):
                last_use[a] = max(last_use.get(a, -1), position[n])
        for r in roots:
            last_use[r] = len(order)

        for pos, n in enumerate(order):
            op, args, attr = G.nodes[n]
            if op == 'refresh':
                if n not in val:
                    run_refreshes([m for m in order if G.op(m) == 'refresh' and layer[m] == layer[n]])
            elif op == 'var':
                x = bindings[attr[0]]
                val[n] = hold(('v', [load(c) for c in x]) if isinstance(x, (list, tuple)) else ('s', load(x)))
            elif op == 'const':
                val[n] = ('c', attr)
            elif op == 'neg':
                val[n] = hold(unary('neg {d} {a}', val[args[0]]))
            elif op == 'add':
                a, b = val[args[0]], val[args[1]]
                if a[0] == 'c':
                    a, b = b, a
                if b[0] == 'c':
                    val[n] = hold(unary('addc {d} {a} ' + num(b[1]), a))
                else:
                    val[n] = hold(binary('add', a, b))
            elif op == 'mul':
                a, b = val[args[0]], val[args[1]]
                if a[0] == 'c' or b[0] == 'c':
                    if a[0] == 'c':
                        a, b = b, a
                    stats['ptct'] += len(a[1]) if a[0] == 'v' else 1
                    val[n] = hold(unary('mulc {d} {a} ' + num(b[1]), a))
                else:
                    stats['ctct'] += max(len(a[1]) if a[0] == 'v' else 1, len(b[1]) if b[0] == 'v' else 1)
                    val[n] = hold(binary('mul', a, b))
            elif op == 'sumslots':
                chunks = ids(val[args[0]])
                acc = chunks[0]
                temps = []
                for c in chunks[1:]:
                    d = new_id()
                    cmds.append(f'add {d} {acc} {c}')
                    temps.append(d)
                    acc = d
                stats['sums'] += 1
                val[n] = hold(('s', slot_sum(acc)))
                cmds.extend(f'free {t}' for t in temps)
            elif op == 'barrier':
                val[n] = hold(val[args[0]])
            elif op == 'pack':
                plain = np.full(slot_count, attr[0])
                plain[: len(args)] = 0.0
                acc = None
                temps = []
                for g, a in enumerate(args):
                    v = val[a]
                    if v[0] == 'c':
                        plain[g] = v[1]
                        continue
                    t = new_id()
                    cmds.append(f'mulv {t} {v[1]} {onehot(g)}')
                    temps.append(t)
                    if acc is None:
                        acc = t
                    else:
                        d = new_id()
                        cmds.append(f'add {d} {acc} {t}')
                        temps.append(d)
                        acc = d
                stats['ptct'] += sum(1 for a in args if val[a][0] != 'c')
                if np.any(plain != 0.0):
                    d = new_id()
                    cmds.append(f'addv {d} {acc} {vector(("plain", n), plain)}')
                    acc = d
                else:
                    temps.remove(acc)
                val[n] = hold(('s', acc))
                cmds.extend(f'free {t}' for t in temps)
            elif op == 'extract':
                t = new_id()
                cmds.append(f'mulv {t} {val[args[0]][1]} {onehot(attr[0])}')
                stats['ptct'] += 1
                stats['sums'] += 1
                val[n] = hold(('s', slot_sum(t)))
                cmds.append(f'free {t}')
            elif op == 'cheb':
                coeffs, lo, hi = attr
                cs = [2 * coeffs[0]] + list(coeffs[1:])
                v = val[args[0]]
                stats['cheb'] += len(v[1]) if v[0] == 'v' else 1
                tail = f' {num(lo)} {num(hi)} {len(cs)} ' + ' '.join(num(c) for c in cs)
                val[n] = hold(unary('cheb {d} {a}' + tail, v))
            else:
                raise ValueError(op)
            for a in set(args):
                if last_use.get(a) == pos and a in val:
                    release(val[a])
        outputs = []
        flat: List[int] = []
        for r in roots:
            v = val[r]
            if v[0] == 'c':
                raise ValueError("An output of the aggregation is a plaintext constant.")
            flat += ids(v)
        cts = fetch(flat)
        i = 0
        for r in roots:
            k = len(ids(val[r]))
            outputs.append(cts[i : i + k] if val[r][0] == 'v' else cts[i])
            i += k
        for r in roots:
            release(val[r])
        cmds.append('sync')
        w.call(cmds)
        stats['seconds'] = time.perf_counter() - t_start
        return outputs, stats
