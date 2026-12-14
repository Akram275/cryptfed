# GPU aggregation (experimental)

CrypTFed can evaluate a compiled CKKS aggregation on an NVIDIA GPU with
[FIDESlib](https://github.com/CAPS-UMU/FIDESlib). Clients still encrypt and key
holders still decrypt with the pip OpenFHE build; only the server's
homomorphic evaluation moves to the GPU.

```python
orchestrator = CrypTFed(..., fhe_scheme="threshold_ckks", custom_aggregation=median_rule,
                        fhe_device="gpu")      # or "gpu:1" for the second GPU
```

`fhe_device` applies to compiled aggregations (rules written with
`@aggregation` and the built-in FedAvg) under `ckks` and `threshold_ckks`.
Any other combination raises an error rather than silently running on the CPU.
BFV/BGV are not supported because FIDESlib implements CKKS only.

## How it works

FIDESlib ships its own patched OpenFHE, which cannot share a process with the
pip build. The server therefore starts a small worker process
(`cryptfed/gpu/worker.cu`) for each CKKS context. The worker:

1. reads the context, public key, relinearisation key and slot-sum rotation
   keys that the pip build serialised, and moves them to the GPU once;
2. receives the program as one command per operation, with every
   intermediate value kept on the GPU and freed after its last use;
3. writes back only the outputs and, under threshold CKKS, the ciphertexts that
   go to the key holders for a refresh. The refreshed ciphertexts come back
   the same way.

The two sides exchange OpenFHE's binary serialisation through files in a
temporary folder, in `/dev/shm` when it exists. The worker evaluates the same
circuit as the CPU runtime. Products are relinearised at once, while the CPU
runtime defers relinearisation (lazy relinearisation), so the level contract
the compiler checks is unchanged. Results agree with the CPU to within about
1e-9 on the test rules.

## Building the worker

You need CUDA, CMake 3.25 or newer, and a FIDESlib install (FIDESlib 2.1.3 with
its OpenFHE 1.5.1 was tested). Build FIDESlib following its README, then run:

```bash
FIDES_PREFIX=/path/to/fideslib/install ./cryptfed/gpu/build.sh
```

The worker is placed in `cryptfed/gpu/build/cryptfed_gpu_worker`, where
CrypTFed looks for it. To build it elsewhere, set `BUILD_DIR` and point
`CRYPTFED_GPU_WORKER` at the binary. `CXX`, `CUDACXX`, `CUDAHOSTCXX` and
`CUDA_ARCH` (default: the GPUs of the build machine) select the toolchain.

The worker's binary format has to match the pip build: OpenFHE 1.5.x on both
sides, as pinned by CrypTFed.

## When it pays off

The GPU helps when the circuit is deep or wide: comparison rules (median,
trimmed mean, Krum), Chebyshev approximations and large rings. For cheap rules
such as FedAvg, moving the ciphertexts to and from the worker costs more than
the arithmetic, and the CPU is faster. See the measurements below.

<!-- gpu-bench -->

## Limitations

- CKKS only, single-key or threshold.
- One GPU per session; the program is not split across devices.
- The worker is started on the first round and keeps the keys on the GPU until
  the end of the run (`CrypTFed.run()` stops it). A new context starts a new
  worker.
- Refreshes still go through the key holders on the CPU, with one round trip
  per refresh layer.
- Tested on an NVIDIA L40S only.
