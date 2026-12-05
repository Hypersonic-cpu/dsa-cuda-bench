#pragma once
#include <cuda.h>
#include <cutlass/bfloat16.h>
using cutlass::bfloat16_t;
extern "C" __global__ void mqa_attn_return_logits_kernel(const int* __restrict__ CuSeqLenKE, const int* __restrict__ CuSeqLenKS, const float* __restrict__ IndexKScale, __grid_constant__ const CUtensorMap IndexK_desc, __grid_constant__ const CUtensorMap IndexQ_desc, float* __restrict__ Logits, const float* __restrict__ Weights, int seq_len, int seq_len_kv);
extern "C" __global__ void clean_logits__kernel(const int* __restrict__ CuSeqLenKE, const int* __restrict__ CuSeqLenKS, float* __restrict__ Logits, int seq_len, int seq_len_kv);
extern "C" __global__ void tl_topk_impl_kernel(const int* __restrict__ ends, int* __restrict__ index, const float* __restrict__ input, const int* __restrict__ starts, int batch, int seq_len);
extern "C" __global__ void sparse_mla_fwd_kernel(const int* __restrict__ Indices, const bfloat16_t* __restrict__ KV, float* __restrict__ Lse, __grid_constant__ const CUtensorMap Output_desc, __grid_constant__ const CUtensorMap Q_desc, const int* __restrict__ q_start_index_s, int batch, int seq_len, int seq_len_kv);

namespace dsa::generated {
inline constexpr int indexer_threads = 640;
inline constexpr int indexer_smem = 116736;
inline constexpr int clean_logits_threads = 512;
inline constexpr int clean_logits_smem = 0;
inline constexpr int topk_threads = 1024;
inline constexpr int topk_smem = 33840;
inline constexpr int sparse_mla_threads = 384;
inline constexpr int sparse_mla_smem = 229632;
}
