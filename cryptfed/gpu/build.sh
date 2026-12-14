#!/usr/bin/env bash
# Build the GPU worker against a FIDESlib install (which ships its patched OpenFHE).
#
#   FIDES_PREFIX=/path/to/fideslib/install ./build.sh
#
# Optional: CXX, CUDACXX and CUDAHOSTCXX select the compilers, CUDA_ARCH the GPU
# architecture (default: the GPUs of this machine), BUILD_DIR the build folder.
# The worker lands in $BUILD_DIR/cryptfed_gpu_worker; point CRYPTFED_GPU_WORKER at
# it if you build outside the package folder.
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
prefix="${FIDES_PREFIX:?set FIDES_PREFIX to the FIDESlib install prefix}"
bdir="${BUILD_DIR:-$here/build}"
args=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$prefix" -DFIDES_PREFIX="$prefix")
[ -n "$CUDA_ARCH" ] && args+=(-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
[ -n "$CUDAHOSTCXX" ] && args+=(-DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX")
cmake -S "$here" -B "$bdir" "${args[@]}"
cmake --build "$bdir" -j "${JOBS:-8}"
# Some conda toolchains stamp the binary with an x86-64-v3 ISA note that makes the
# loader refuse it on CPUs without AVX2; the worker uses no such instructions.
if command -v objcopy > /dev/null; then
  objcopy --remove-section=.note.gnu.property "$bdir/cryptfed_gpu_worker"
fi
echo "built $bdir/cryptfed_gpu_worker"
