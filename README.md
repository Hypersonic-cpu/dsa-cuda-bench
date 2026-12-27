# DeepSeek-V3.2 DSA CUDA benchmark

This benchmark runs one DeepSeek-V3.2 attention core on Hopper. Decode uses DeepGEMM paged MQA and prefill uses the TileLang FP8 Indexer.
Both feed TileLang Clean Logits, Radix Top-K, and by default pipelined
BF16 Sparse MLA on one CUDA stream by default. Sparse MLA consumes the GPU-generated
selector buffer directly and writes the BF16 output and FP32 base-2 LSE.

## Build

On Linux x86-64, use CMake 3.24 or later, NVCC 12.8 or later, and a C++20 host
compiler. Install GNU patch and initialize the pinned sources once. Subsequent builds work offline.

```sh
./scripts/init_deps.sh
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

Use `--q-len 1` for one decode step or a longer query chunk for prefill
with an existing prefix. All requests have the same lengths and start position,
with independent contiguous KV storage. For example:

```sh
./build/dsa_bench --batch 1   --q-len 1   --kv-len 8192
./build/dsa_bench --batch 8   --q-len 1   --kv-len 8192
./build/dsa_bench --batch 128 --q-len 1   --kv-len 32768
./build/dsa_bench --batch 8   --q-len 128 --kv-len 8192
```

The profile uses one KV group, 64 Indexer heads, 128 MLA heads and fixed
Top-K 2048. Query length can be odd. By default the first query is at
`kv_len - q_len`. Each query must have at least 2048 causal keys.
The batch must fit CUDA grid Y and the buffers must fit memory.

For decode the executable instantiates DeepGEMM's SM90 FP8 paged MQA
kernel at build time. No JIT or Python runtime is needed. Each physical
page holds 64 adjacent K vectors followed by their 64 FP32 scales. Pages
are shuffled across the batch using `--seed`. The page table preserves
logical token order. Compute the schedule once on the
host using the upstream uniform-length split rule, distributing 256-token
segments over one CTA per SM. When KV length is not a multiple of 256,
a timed kernel compacts padded scores before Clean Logits.

For prefill or `--tilelang-indexer` with zero streams, requests share an Indexer
grid. Each request uses ceil(S/2) CTAs. An unused row pads odd query
lengths so a CTA always sees one request's KV interval. The upstream
Indexer uses group-relative KV ranges and a dense output stride. Groups
are sized to keep extra score workspace at or below 512 MiB. The timed
path copies each valid score slice device-to-device into the compact
batch-major layout before Clean Logits. These copies are included in
CUDA event timing but may not incur modeled cycles in FlashGPU-Sim.
A group size of one uses the original path without copies.

Positive stream counts also select TileLang. `--indexer-streams 1` launches one grid per request in
sequence. Positive values above one distribute those launches across
streams with events before and after the Indexer stage.

Clean Logits and Top-K each run once on
`B*S` rows in batch-major order, including selector initialization before
Top-K. Scores occupy `4*B*S*L` bytes. Key indices stay local to each request.
The default Sparse MLA launch processes the batch using grid Y. Input preparation,
tensor map creation and validation run outside the timed region.

The synthetic Indexer input follows the pinned TileLang example. Q and K
are standard-normal BF16 values and head weights are standard-normal FP32
values. Q is cast directly to E4M3FN. Each K row is scaled by
`max(max(abs(K)), 1e-4) / 448` before conversion to E4M3FN, with the scale
passed to the Indexer. `--seed` gives repeatable inputs with the same
benchmark build. The C++ generator uses a different random stream from PyTorch.

Before any Top-K launch in full mode, one untimed Indexer/Clean pass checks
the first radix threshold bucket using the actual FP32 logits and the
selector's FP16 binning. The report lists the size for each query in query
order (row = b*S + s), the maximum, and a histogram in `size:query_count` format. The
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
contiguous tensors next to the manifest. B is given by `--batch` and checked
through the tensor file sizes. S and L are per-request lengths.

| File | Shape | Storage |
| --- | --- | --- |
| `index_q.bin` | `[B,S*64,128]` | FP8 E4M3FN |
| `index_k.bin` | `[B,L,128]` | FP8 E4M3FN |
| `index_k_scale.bin` | `[B,L]` | FP32 |
| `weights.bin` | `[B,S,64]` | FP32 |
| `mla_q.bin` | `[B,S,128,576]` | BF16 |
| `mla_kv.bin` | `[B,L,1,576]` | BF16 |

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
./scripts/init_deps.sh
CUDA_VISIBLE_DEVICES= python codegen/generate.py --upstream third_party/tilelang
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
OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 DSA_SIM_FRONTEND=sass-functional \
CUDA_INSTALL_PATH=/path/to/cuda-12.8 \
FLASHGPU_SASS_NVDISASM=/path/to/newer/nvdisasm \
./scripts/run_sim.sh /path/to/FlashGPU-Sim build/sim-smoke
```

Pass additional benchmark arguments after the run directory to override the
default smoke shape (`S=2, L=2049`). Use absolute paths for capture manifests.

The H100 SASS functional path has been checked with `--validate` on
`(B,S,L) = (1,1,8192), (3,1,2051), (2,3,2053)` using eight threads.
Functional mode checks results and does not measure GPU latency.

Set `DSA_SIM_FRONTEND=ptx` to run PTX timing with SASS-guided PTX reordering.
The launcher enables both PTX reorder options and copies the H100
`sass_primary_hints.rules` into the run directory.

## FlashMLA decode on SM90

Use `--flashmla --q-len 1` to replace the BF16 sparse consumer with the
[DeepSeek SM90 sparse FP8 decoder](https://github.com/deepseek-ai/FlashMLA/tree/472477e875b746c731eb63669bd81b7def9679db/csrc/sm90/decode/sparse_fp8).
This option is independent of the Indexer choice. The default BF16
path remains available for decode and chunked prefill.

```sh
build/dsa_bench --flashmla --batch 8 --q-len 1 --kv-len 8192 --warmup 0 --iters 1 --validate
```

Input preparation packs each token as 512 E4M3 bytes, four FP32 scales
and 64 BF16 RoPE values (656 bytes). The reference uses the dequantized
KV. Scheduler metadata is computed once before timing. Each timed iteration
converts local selector IDs into physical token IDs, runs the two-CTA
cluster kernel and reduces split outputs with the upstream combine kernel.
FlashMLA returns natural-log LSE, converted to log2 for validation.

Git pins DeepGEMM, FlashMLA and TileLang as [submodules](third_party/README.md).
The peer address helper uses PTX mapa for the other CTA in the two-block
X grid so it does not depend on Hopper's physical pointer bit encoding.
Each kernel family uses its own upstream CUTLASS checkout.
