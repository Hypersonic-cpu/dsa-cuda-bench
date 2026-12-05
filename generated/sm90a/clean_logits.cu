#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <math_constants.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void clean_logits__kernel(const int* __restrict__ CuSeqLenKE, const int* __restrict__ CuSeqLenKS, float* __restrict__ Logits, int seq_len, int seq_len_kv);
extern "C" __global__ void __launch_bounds__(512, 1) clean_logits__kernel(const int* __restrict__ CuSeqLenKE, const int* __restrict__ CuSeqLenKS, float* __restrict__ Logits, int seq_len, int seq_len_kv) {
  int cu_k_s = CuSeqLenKS[((int64_t)((int)blockIdx.x))];
  int cu_k_e = CuSeqLenKE[((int64_t)((int)blockIdx.x))];
  for (int n_i = 0; n_i < ((seq_len_kv + 4095) >> 12); ++n_i) {
    for (int k_i = 0; k_i < 8; ++k_i) {
      if (((((n_i * 4096) + (k_i * 512)) + ((int)threadIdx.x)) < cu_k_s) || (cu_k_e <= (((n_i * 4096) + (k_i * 512)) + ((int)threadIdx.x)))) {
        if ((((n_i * 4096) + (k_i * 512)) + ((int)threadIdx.x)) < seq_len_kv) {
          Logits[((((((int64_t)n_i) * (int64_t)4096) + (((int64_t)k_i) * (int64_t)512)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len_kv))) + ((int64_t)((int)threadIdx.x)))] = -CUDART_INF_F;
        }
      }
    }
  }
}
