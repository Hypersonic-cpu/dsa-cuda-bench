# DeepSeek-V3.2 DSA CUDA benchmark

This benchmark runs one DeepSeek-V3.2 attention core on Hopper. The default
path launches the TileLang FP8 Indexer, Clean Logits, Radix Top-K, and pipelined
BF16 Sparse MLA on one CUDA stream. Sparse MLA consumes the GPU-generated
selector buffer directly and writes the BF16 output and FP32 base-2 LSE.

## Build

On Linux x86-64, use CMake 3.24 or later, NVCC 12.8 or later, and a C++20 host
compiler. The included SM90a sources and headers suffice to build offline.

```sh
./scripts/build.sh
cuobjdump --list-elf build/dsa_bench
cuobjdump --list-ptx build/dsa_bench
cuobjdump --dump-resource-usage build/dsa_bench
readelf -d build/dsa_bench
```

The executable embeds `sm_90a` SASS and `compute_90a` PTX, displayed by
`cuobjdump` as `sm_90a.ptx`. It links the shared CUDA runtime and driver.
The build records complete compiler invocations in
`build/compile_commands.json`. CUDA 12.8.93 and GCC 11.4 were used for the
verified build.

## Run on Hopper

```sh
./build/dsa_bench --batch 1 --q-len 128 --kv-len 8192 --topk 2048 \
  --warmup 5 --iters 10 --seed 0 --validate
./scripts/profile.sh --q-len 128 --kv-len 8192
```

The profile uses one contiguous KV group, 64 Indexer heads, 128 MLA heads,
and Top-K fixed at 2048. It accepts even query counts and up to 32768 KV
tokens. By default the first query is at `kv_len - q_len`. The causal range
of each query must contain at least 2048 keys. The timer includes all four
launches and the upstream selector-buffer zero initialization. Input
preparation and validation run outside the timed region.

The synthetic Indexer input follows the pinned TileLang example. Q and K
are standard-normal BF16 values and head weights are standard-normal FP32
values. Q is cast directly to E4M3FN. Each K row is scaled by
`max(max(abs(K)), 1e-4) / 448` before conversion to E4M3FN, with the scale
passed to the Indexer. `--seed` gives repeatable inputs with the same
benchmark build. The C++ generator uses a different random stream from PyTorch.

Before any Top-K launch in full mode, one untimed Indexer/Clean pass checks
the first radix threshold bucket using the actual FP32 logits and the
selector's FP16 binning. The report lists the size for each query in query
order, the maximum, and a histogram in `size:query_count` format. The
benchmark exits with an error if any bucket exceeds 4096 entries. This applies
to synthetic and captured inputs. Per-kernel profiles also show the untimed
preflight launches. `--mode consumer-only` uses a diagnostic selector fixture.

`--validate` checks every selector for bounds and uniqueness. In full mode it
also checks the masked logit range and Top-K score threshold on every row, then
compares sampled Indexer scores and MLA outputs/LSE with CPU references.
H100 timing, Nsight Compute results, and comparison with the upstream JIT
remain to be measured on Hopper hardware.

### Captured layer inputs

Pass `--input-file /path/to/manifest.txt` with a manifest whose first five
fields are `dsa-capture-le-v1 q_len kv_len q_start attention_scale`. Use the
same shape and position in the CLI and the compiled attention scale
(`0.0416666666666667`). Retain model revision, layer, sequence provenance, and
tensor hashes with the capture. Put the following raw little-endian,
contiguous tensors next to the manifest.

| File | Shape | Storage |
| --- | --- | --- |
| `index_q.bin` | `[S*64,128]` | FP8 E4M3FN |
| `index_k.bin` | `[L,128]` | FP8 E4M3FN |
| `index_k_scale.bin` | `[L]` | FP32 |
| `weights.bin` | `[S,64]` | FP32 |
| `mla_q.bin` | `[1,S,128,576]` | BF16 |
| `mla_kv.bin` | `[1,L,1,576]` | BF16 |

The executable derives the causal ranges and Q-start buffer from the
position.

## Regenerate CUDA

The generator uses the pinned TileLang example definitions and its CUDA
lowering and host-wrapper APIs. It leaves the input sequence dimensions
dynamic, applies each example's pass config and writes the device source, its
launch ABI, reference IR, host wrapper, and per-kernel SHA-256.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r codegen/requirements.txt
git clone --depth 1 --branch v0.1.15 https://github.com/tile-ai/tilelang.git /tmp/dsa-tilelang
CUDA_VISIBLE_DEVICES= python codegen/generate.py --upstream /tmp/dsa-tilelang
./scripts/build.sh
```

Triton is imported by the upstream example's reference utilities during
generation. The lowered kernels come from TileLang's NVIDIA CUDA backend.
One [upstream example patch](codegen/patches/sparse_mla_lse.patch) writes the
base-2 LSE already calculated by the MLA kernel, matching the upstream
non-pipelined example's output convention. The native launcher prepares the
generated TMA descriptors once per input and uses `cudaLaunchKernel` on the
same stream for all stages. The generated host wrapper is retained as the ABI
reference.

## FlashGPU-Sim

With a built FlashGPU-Sim checkout, the launcher copies the Hopper SASS
configuration into the run directory and runs one full iteration by default.
Select strict functional execution with `DSA_SIM_FRONTEND=sass-functional`.

```sh
OMP_NUM_THREADS=32 DSA_SIM_FRONTEND=sass-functional \
CUDA_INSTALL_PATH=/path/to/cuda-12.8 \
FLASHGPU_SASS_NVDISASM=/path/to/newer/nvdisasm \
./scripts/run_sim.sh /path/to/FlashGPU-Sim build/sim-smoke
```

Pass additional benchmark arguments after the run directory to override the
default smoke shape (`S=2, L=2049`). Use absolute paths for capture manifests.

The local SASS functional smoke test with `OMP_NUM_THREADS=32` stopped in the
Indexer after 1078 SASS instructions because the simulator lacks functional
semantics for `VIMNMX3`. SASS timing also stopped on the same instruction.
End-to-end simulation and selector-to-KV profiling require simulator coverage
for the emitted instructions.

Set `DSA_SIM_FRONTEND=ptx` to run PTX timing with SASS-guided PTX reordering.
The launcher enables both PTX reorder options and copies the H100
`sass_primary_hints.rules` into the run directory. The local 32-thread run
aborted while preparing the Indexer because the generated guide lacked a
primary SASS item for an ordered `mbarrier` anchor.
