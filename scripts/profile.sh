#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ncu=$(command -v "${NCU:-ncu}")
exec sudo --preserve-env=CUDA_VISIBLE_DEVICES -- "$ncu" --kernel-name-base function \
    --kernel-name 'regex:^(mqa_attn_return_logits_kernel|clean_logits__kernel|tl_topk_impl_kernel|sparse_mla_fwd_kernel)$' \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    "${DSA_BENCH:-"$root/build/dsa_bench"}" --warmup 0 --iters 1 "$@"
