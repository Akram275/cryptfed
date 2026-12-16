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

The GPU helps most when the circuit is deep and needs no refresh: deep
arithmetic rules, comparison rules that fit one context such as the clipped
mean, and large rings. Rules with many refreshes (median, Krum, FoolsGold) gain
little, because the refreshes run on the key holders' CPUs. For cheap rules
such as FedAvg, moving the ciphertexts to and from the worker costs more than
the arithmetic, and the CPU is faster. See the measurements below.

## Measurements

One L40S, shared with other jobs that used about half of it, against 8 CPU
threads on a shared 96-core server (load 45-140 during the runs). Arithmetic rules: 10 clients, a LeNet-5 sized
model (61,706 parameters), single-key CKKS. Comparison rules: 10 clients, one
ciphertext of 16,384 parameters; the clipped mean is single-key and needs no
refresh, the seven others run under threshold CKKS with 3 key holders, whose
refreshes run on the CPU in both columns. *Warm* excludes
starting the worker and uploading the keys, which happens once per session.

| Rule | Ring | Depth | Refreshes | CPU (s) | GPU warm (s) | GPU cold (s) | Speed-up | max \|GPU - CPU\| |
|---|---|---|---|---|---|---|---|---|
| FedAvg | 2^13 | 1 | 0 | 0.09 | 0.54 | 1.53 | 0.17x (slower) | 4e-11 |
| q-FFL | 2^14 | 3 | 0 | 16.0 | 0.97 | 2.14 | 16.4x | 2e-08 |
| Centered clipping | 2^15 | 8 | 0 | 10.3 | 1.65 | 3.90 | 6.3x | 1e-10 |
| RFA | 2^15 | 9 | 0 | 27.5 | 1.86 | 5.24 | 14.8x | 9e-06 |
| FLTrust | 2^16 | 17 | 0 | 104.3 | 3.63 | 11.5 | 28.8x | 1e-09 |
| trust_fedavg (README example) | 2^14 | 5 | 0 | 29.2 | 1.10 | 8.01 | 26.6x | 5e-08 |
| Clipped mean | 2^16 | 14 | 0 | 61.4 | 1.61 | 11.0 | 38.2x | 4e-10 |
| Coordinate median | 2^15 | 8 | 103 | 36.3 | 39.3 | 49.5 | 0.92x (slower) | 4e-08 |
| Trimmed mean | 2^15 | 8 | 115 | 72.7 | 36.0 | 56.2 | 2.0x | 2e-08 |
| Krum | 2^15 | 8 | 155 | 123.8 | 42.8 | 39.6 | 2.9x | 2e-09 |
| Multi-Krum | 2^15 | 8 | 217 | 99.3 | 80.4 | 89.8 | 1.2x | 2e-09 |
| Bulyan | 2^15 | 9 | 314 | 237.4 | 76.3 | 107.7 | 3.1x | 5e-08 |
| FLAME | 2^16 | 12 | 399 | 651.6 | 236.8 | 281.5 | 2.8x | 4e-09 |
| FoolsGold | 2^16 | 12 | 1565 | 1765.2 | 924.6 | 978.9 | 1.9x | 3e-08 |

What the numbers say:

- **Shallow rules stay on the CPU.** FedAvg is a single weighted sum at depth 1;
  shipping the ciphertexts to the worker costs more than the arithmetic, so the
  GPU is about 6x slower. Keep `fhe_device="cpu"` (the default) for it.
- **Deeper arithmetic rules gain 6-38x**, more as depth and ring grow (centered
  clipping at depth 8: 6x, FLTrust at depth 17: 29x, a clipped mean at depth 14: 38x).
- **Comparison rules that need refreshes gain at most 3x**, and the median
  nothing. The refreshes are masked decryptions by the key holders, which stay on
  the CPU: they take 64-79% of the GPU time (Krum: 31 of 43 s). The circuit
  itself runs 3-8x faster on the GPU. These circuits fit contexts of depth 8-12,
  which leave little work per operation to parallelise. The refreshes run the
  same code on both devices, yet took up to 2.7x longer in the GPU runs of the
  median and Multi-Krum, which reflects the server's load rather than the backend.
- **Results agree with the CPU** to 1e-7 or better, except RFA (1e-5), whose
  Weiszfeld weights amplify rounding differences; that is still far below the
  rule's own approximation error.

To time your own rule, call `CompiledAggregator.set_device("gpu")` and compare
`run_round` against the default CPU device.

## Limitations

- CKKS only, single-key or threshold.
- One GPU per session; the program is not split across devices.
- The worker is started on the first round and keeps the keys on the GPU until
  the end of the run (`CrypTFed.run()` stops it). A new context starts a new
  worker.
- Refreshes still go through the key holders on the CPU, with one round trip
  per refresh layer.
- Tested on an NVIDIA L40S only.
