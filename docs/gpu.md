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

## Measurements

One L40S against 8 CPU threads on a shared 96-core server (load 190-240 during the
runs, which inflates the CPU times). Arithmetic rules: 10 clients, a LeNet-5 sized
model (61,706 parameters), single-key CKKS. Comparison rules: 10 clients, one
ciphertext of 16,384 parameters; the clipped mean is single-key and needs no
refresh, the four others run under threshold CKKS with 3 key holders, whose
refreshes run on the CPU in both columns. *Warm* excludes
starting the worker and uploading the keys, which happens once per session.

| Rule | Ring | Depth | Refreshes | CPU (s) | GPU warm (s) | GPU cold (s) | Speed-up | max \|GPU - CPU\| |
|---|---|---|---|---|---|---|---|---|
| FedAvg | 2^13 | 1 | 0 | 0.14 | 0.58 | 1.50 | 0.25x (slower) | 4e-11 |
| q-FFL | 2^14 | 3 | 0 | 32.0 | 1.47 | 2.21 | 21.7x | 1e-08 |
| Centered clipping | 2^15 | 8 | 0 | 60.4 | 1.92 | 4.18 | 31.5x | 1e-10 |
| RFA | 2^15 | 9 | 0 | 83.9 | 2.14 | 10.4 | 39.3x | 1e-05 |
| FLTrust | 2^16 | 17 | 0 | 344.8 | 4.37 | 12.6 | 78.9x | 2e-09 |
| trust_fedavg (README example) | 2^15 | 7 | 0 | 32.6 | 1.91 | 9.20 | 17.1x | 3e-10 |
| Clipped mean | 2^16 | 17 | 0 | 307.9 | 2.17 | 20.3 | 141.9x | 3e-10 |
| Coordinate median | 2^15 | 10 | 99 | 289.6 | 57.6 | 77.8 | 5.0x | 6e-08 |
| Trimmed mean | 2^15 | 10 | 108 | 309.9 | 77.8 | 106.1 | 4.0x | 2e-08 |
| Krum | 2^15 | 8 | 342 | 746.5 | 213.3 | 254.6 | 3.5x | 2e-09 |
| Multi-Krum | 2^15 | 8 | 510 | 850.2 | 294.7 | 354.9 | 2.9x | 2e-09 |

What the numbers say:

- **Shallow rules stay on the CPU.** FedAvg is a single weighted sum at depth 1;
  shipping the ciphertexts to the worker costs more than the arithmetic, so the
  GPU is about 4x slower. Keep `fhe_device="cpu"` (the default) for it.
- **Deep arithmetic rules gain 17-140x**, more as depth and ring grow (q-FFL at
  depth 3: 22x, FLTrust at depth 17: 79x, a clipped mean at depth 17: 142x).
- **Comparison rules that need refreshes gain 3-5x.** The refreshes are
  masked decryptions by the key holders, which stay on the CPU: they take 80-85%
  of the GPU time (Krum: 181 of 213 s). The circuit itself runs 15-20x faster
  on the GPU (median: 12 s against 233 s once refreshes are taken out). A
  comparison rule shallow enough to need no refresh, like the clipped mean,
  gains as much as the deep arithmetic rules.
- **Results agree with the CPU** to 1e-8 or better, except RFA (1e-5), whose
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
