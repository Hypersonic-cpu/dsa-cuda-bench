#!/usr/bin/env bash
set -eo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 FLASHGPU_SIM_ROOT RUN_DIRECTORY [dsa_bench arguments...]" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
sim=$(realpath -- "$1")
run=$(realpath -m -- "$2")
shift 2
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-"$(dirname -- "$(dirname -- "$(realpath -- "$(command -v nvcc)")")")"}
binary=$(realpath -- "${DSA_BENCH:-"$root/build/dsa_bench"}")
# The simulator's setup script uses optional unset variables and pipelines
# that intentionally stop reading early.
set +o pipefail
if ! source "$sim/setup_environment"; then
    exit 1
fi
set -o pipefail
set -u
config="$sim/configs/SM90_H100_SASS_FRONTEND"
frontend=${DSA_SIM_FRONTEND:-sass-timing}
case "$frontend" in
    sass-timing|sass-functional|ptx) ;;
    *) echo "Expected DSA_SIM_FRONTEND=sass-timing, sass-functional, or ptx" >&2; exit 2 ;;
esac
mkdir -p -- "$run"
cp -- "$config/gpgpusim.config" "$config/config_ampere_islip.icnt" "$run"
sed -i -E "s/^(-gpgpu_execution_frontend[[:space:]]+)[^[:space:]#]+/\1$frontend/" "$run/gpgpusim.config"
if [[ $frontend == ptx ]]; then
    sed -i -E 's/^(-gpgpu_ptx_(reorder|reorder_sass_guided)[[:space:]]+)[01]/\11/' "$run/gpgpusim.config"
    cp -- "$sim/configs/SM90_H100/sass_primary_hints.rules" "$run"
    export PTX_SIM_MODE_FUNC=0
fi
export FLASHGPU_SASS_BINARY="$binary"
export FLASHGPU_SASS_ARCH=sm90
export FLASHGPU_SASS_DECODE_TOOL="$sim/src/gpgpu-sim/flash/sass/tools/dump_kernel_sassir.py"
export FLASHGPU_SASS_PYTHON="${FLASHGPU_SASS_PYTHON:-$(command -v python3)}"
export FLASHGPU_SASS_NVDISASM="${FLASHGPU_SASS_NVDISASM:-"$CUDA_INSTALL_PATH/bin/nvdisasm"}"
export FLASHGPU_SASS_CUOBJDUMP="${FLASHGPU_SASS_CUOBJDUMP:-"$CUDA_INSTALL_PATH/bin/cuobjdump"}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
if (( $# == 0 )); then
    set -- --q-len 2 --kv-len 2049 --validate
fi
cd -- "$run"
echo "FlashGPU-Sim frontend=$frontend OMP_NUM_THREADS=$OMP_NUM_THREADS"
exec "$binary" --warmup 0 --iters 1 "$@"
