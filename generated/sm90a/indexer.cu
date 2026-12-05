#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/instruction/wgmma.h>
#include <tl_templates/cuda/intrin.h>
#include <tl_templates/cuda/barrier.h>
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/cuda_fp8.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void mqa_attn_return_logits_kernel(const int* __restrict__ CuSeqLenKE, const int* __restrict__ CuSeqLenKS, const float* __restrict__ IndexKScale, __grid_constant__ const CUtensorMap IndexK_desc, __grid_constant__ const CUtensorMap IndexQ_desc, float* __restrict__ Logits, const float* __restrict__ Weights, int seq_len, int seq_len_kv);
extern "C" __global__ void __launch_bounds__(640, 1) mqa_attn_return_logits_kernel(const int* __restrict__ CuSeqLenKE, const int* __restrict__ CuSeqLenKS, const float* __restrict__ IndexKScale, __grid_constant__ const CUtensorMap IndexK_desc, __grid_constant__ const CUtensorMap IndexQ_desc, float* __restrict__ Logits, const float* __restrict__ Weights, int seq_len, int seq_len_kv) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* index_q_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* index_k_shared = ((void*)((char*)buf_dyn_shmem + 16384));
  void* workspace = ((void*)((char*)buf_dyn_shmem + 114688));
  __shared__ __align__(16) uint64_t mbarrier_mem[7];
  auto mbarrier = reinterpret_cast<Barrier*>(mbarrier_mem);
  int cu_k_s_min = 0;
  int cu_k_e_max = 0;
  float weights[8];
  float index_k_scale_fragment[8];
  float s_reshaped[64];
  float logits[8];
  if (tl::tl_shuffle_elect<0>()) {
    tl::prefetch_tma_descriptor(IndexQ_desc);
    tl::prefetch_tma_descriptor(IndexK_desc);
  }
  if (tl::tl_shuffle_elect<0>()) {
    mbarrier[0].init(1);
    mbarrier[1].init(1);
    mbarrier[2].init(1);
    mbarrier[3].init(512);
    mbarrier[4].init(512);
    mbarrier[5].init(512);
    mbarrier[6].init(1);
  }
  tl::fence_barrier_init();
  __syncthreads();
  if (tl::tl_shuffle_elect<640>()) {
    mbarrier[6].arrive_and_expect_tx(16384);
    tl::tma_load(IndexQ_desc, mbarrier[6], (&(((fp8_e4_t*)index_q_shared)[0])), 0, (((int)blockIdx.x) * 128));
  }
  if (((int)threadIdx.x) < 128) {
    cu_k_s_min = 2147483647;
    cu_k_e_max = -2147483648;
    for (int bq_i = 0; bq_i < 2; ++bq_i) {
      int condval;
      if ((((((int)blockIdx.x) * 2) + bq_i) < seq_len)) {
        condval = CuSeqLenKS[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + ((int64_t)bq_i))];
      } else {
        condval = 0;
      }
      cu_k_s_min = min(cu_k_s_min, min(condval, seq_len_kv));
    }
    for (int bq_i_1 = 0; bq_i_1 < 2; ++bq_i_1) {
      int condval_1;
      if ((((((int)blockIdx.x) * 2) + bq_i_1) < seq_len)) {
        condval_1 = CuSeqLenKE[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + ((int64_t)bq_i_1))];
      } else {
        condval_1 = 0;
      }
      cu_k_e_max = max(cu_k_e_max, min(condval_1, seq_len_kv));
    }
    for (int nbn_i = 0; nbn_i < (((cu_k_e_max + 255) - cu_k_s_min) >> 8); ++nbn_i) {
      mbarrier[((nbn_i % 3) + 3)].wait((((nbn_i % 6) / 3) ^ 1));
      if (tl::tl_shuffle_elect<128>()) {
        mbarrier[(nbn_i % 3)].arrive_and_expect_tx(32768);
        tl::tma_load(IndexK_desc, mbarrier[(nbn_i % 3)], (&(((fp8_e4_t*)index_k_shared)[((nbn_i % 3) * 32768)])), 0, ((nbn_i * 256) + cu_k_s_min));
      }
    }
  } else {
    cu_k_s_min = 2147483647;
    cu_k_e_max = -2147483648;
    for (int bq_i_2 = 0; bq_i_2 < 2; ++bq_i_2) {
      int condval_2;
      if ((((((int)blockIdx.x) * 2) + bq_i_2) < seq_len)) {
        condval_2 = CuSeqLenKS[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + ((int64_t)bq_i_2))];
      } else {
        condval_2 = 0;
      }
      cu_k_s_min = min(cu_k_s_min, min(condval_2, seq_len_kv));
    }
    for (int bq_i_3 = 0; bq_i_3 < 2; ++bq_i_3) {
      int condval_3;
      if ((((((int)blockIdx.x) * 2) + bq_i_3) < seq_len)) {
        condval_3 = CuSeqLenKE[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + ((int64_t)bq_i_3))];
      } else {
        condval_3 = 0;
      }
      cu_k_e_max = max(cu_k_e_max, min(condval_3, seq_len_kv));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float broadcast_var = 0x0p+0f/*0.000000e+00*/;
      float2 condval_4;
      if ((((((int)blockIdx.x) * 2) + ((((int)threadIdx.x) - 128) >> 8)) < seq_len)) {
        condval_4 = *(float2*)(Weights + (((((((int64_t)((int)blockIdx.x)) * (int64_t)128) + (((((int64_t)((int)threadIdx.x)) - (int64_t)128) >> (int64_t)8) * (int64_t)64)) + ((((((int64_t)((int)threadIdx.x)) >> (int64_t)7) + (int64_t)1) & (int64_t)1) * (int64_t)32)) + (((int64_t)i) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)3) * (int64_t)2)));
      } else {
        condval_4 = make_float2(broadcast_var, broadcast_var);
      }
      *(float2*)(weights + (i * 2)) = condval_4;
    }
    for (int nbn_i_1 = 0; nbn_i_1 < (((cu_k_e_max + 255) - cu_k_s_min) >> 8); ++nbn_i_1) {
      #pragma unroll
      for (int i_1 = 0; i_1 < 8; ++i_1) {
        float condval_5;
        if (((((((((((nbn_i_1 * 256) + ((i_1 >> 1) * 64)) + (((((int)threadIdx.x) & 127) >> 5) * 16)) + ((i_1 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) + cu_k_s_min) < seq_len_kv) && (0 <= ((((((nbn_i_1 * 256) + ((i_1 >> 1) * 64)) + (((((int)threadIdx.x) & 127) >> 5) * 16)) + ((i_1 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) + cu_k_s_min))) && (0 <= ((((((nbn_i_1 * 256) + ((i_1 >> 1) * 64)) + (((((int)threadIdx.x) & 127) >> 5) * 16)) + ((i_1 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) + cu_k_s_min))) && (((((((nbn_i_1 * 256) + ((i_1 >> 1) * 64)) + (((((int)threadIdx.x) & 127) >> 5) * 16)) + ((i_1 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) + cu_k_s_min) < seq_len_kv))) {
          condval_5 = IndexKScale[((((((((int64_t)nbn_i_1) * (int64_t)256) + ((((int64_t)i_1) >> (int64_t)1) * (int64_t)64)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)127) >> (int64_t)5) * (int64_t)16)) + ((((int64_t)i_1) & (int64_t)1) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)2)) + ((int64_t)cu_k_s_min))];
        } else {
          condval_5 = 0x0p+0f/*0.000000e+00*/;
        }
        index_k_scale_fragment[i_1] = condval_5;
      }
      if (nbn_i_1 == 0) {
        mbarrier[6].wait(0);
      }
      mbarrier[(nbn_i_1 % 3)].wait(((nbn_i_1 % 6) / 3));
      {
        tl::GmmaDescriptor desc_a;
        tl::GmmaDescriptor desc_b;
        tl::__sync_thread_partial(3, 512);
        tl::initialize_wgmma_descriptor<1, 1, 64>(desc_a, (&(((fp8_e4_t*)index_k_shared)[0])));
        tl::increase_descriptor_offset<int>(desc_a, ((nbn_i_1 % 3) * 32768));
        tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b, (&(((fp8_e4_t*)index_q_shared)[0])));
        tl::warpgroup_fence_operand(reinterpret_cast<float*>(s_reshaped + 0), 64);
        tl::warpgroup_arrive();
        #pragma unroll
        for (int i_2 = 0; i_2 < 4; ++i_2) {
          #pragma unroll
          for (int ki = 0; ki < 4; ++ki) {
            tl::wgmma_ss<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 64, 32, 32, false, false, 1, 1>(uint64_t(desc_a + (((i_2 * 8192) + (ki * 32)) >> 4)), uint64_t(desc_b + ((((((((int)threadIdx.x) >> 7) + 3) & 3) * 4096) + (ki * 32)) >> 4)), ((uint32_t*)(s_reshaped + (i_2 * 16))), ((0 < ki) ? 1 : 0));
          }
        }
        tl::warpgroup_commit_batch();
        tl::warpgroup_wait<0>();
        tl::warpgroup_fence_operand(reinterpret_cast<float*>(s_reshaped + 0), 64);
      }
      mbarrier[((nbn_i_1 % 3) + 3)].arrive();
      #pragma unroll
      for (int i_3 = 0; i_3 < 32; ++i_3) {
        float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
        float2 __1;
          float2 __2;
            float2 __3;
              float2 v_ = *(float2*)(s_reshaped + (i_3 * 2));
              float2 v__1 = make_float2(broadcast_var_1, broadcast_var_1);
              __3.x = max(v_.x, v__1.x);
              __3.y = max(v_.y, v__1.y);
            float2 v__2 = *(float2*)(weights + (((i_3 & 7) >> 1) * 2));
            __2.x = (__3.x*v__2.x);
            __2.y = (__3.y*v__2.y);
          float2 v__3 = make_float2(index_k_scale_fragment[(((i_3 >> 3) * 2) + (i_3 & 1))], index_k_scale_fragment[(((i_3 >> 3) * 2) + (i_3 & 1))]);
          __1.x = (__2.x*v__3.x);
          __1.y = (__2.y*v__3.y);
        *(float2*)(s_reshaped + (i_3 * 2)) = __1;
      }
      #pragma unroll
      for (int i_4 = 0; i_4 < 8; ++i_4) {
        logits[i_4] = 0x0p+0f/*0.000000e+00*/;
        #pragma unroll
        for (int rv = 0; rv < 8; ++rv) {
          logits[i_4] = (logits[i_4] + s_reshaped[(((((i_4 >> 1) * 16) + ((rv & 3) * 4)) + ((i_4 & 1) * 2)) + (rv >> 2))]);
        }
        tl::__sync_thread_partial(3, 512);
        logits[i_4] = tl::AllReduce<tl::SumOp, 256, 128, 128, tl::NamedBarrier<512>>::run(logits[i_4], (&(((float*)workspace)[0])));
        logits[i_4] = tl::AllReduce<tl::SumOp, 4, 1, 128, tl::NamedBarrier<512>>::run(logits[i_4]);
      }
      if ((((((int)threadIdx.x) & 3) * 2) + (((((int)threadIdx.x) >> 7) + 1) & 1)) == 0) {
        if (((((int)blockIdx.x) * 2) + ((((int)threadIdx.x) - 128) >> 8)) < seq_len) {
          #pragma unroll
          for (int i_5 = 0; i_5 < 8; ++i_5) {
            if (0 <= ((((((nbn_i_1 * 256) + ((i_5 >> 1) * 64)) + (((((int)threadIdx.x) & 127) >> 5) * 16)) + ((i_5 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) + cu_k_s_min)) {
              if (((((((nbn_i_1 * 256) + ((i_5 >> 1) * 64)) + (((((int)threadIdx.x) & 127) >> 5) * 16)) + ((i_5 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) + cu_k_s_min) < seq_len_kv) {
                Logits[(((((((((int64_t)nbn_i_1) * (int64_t)256) + ((((int64_t)i_5) >> (int64_t)1) * (int64_t)64)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)127) >> (int64_t)5) * (int64_t)16)) + ((((int64_t)i_5) & (int64_t)1) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)2)) + (((((int64_t)((int)blockIdx.x)) * (int64_t)2) + ((((int64_t)((int)threadIdx.x)) - (int64_t)128) >> (int64_t)8)) * ((int64_t)seq_len_kv))) + ((int64_t)cu_k_s_min))] = logits[i_5];
              }
            }
          }
        }
      }
    }
  }
}
