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
#include <tl_templates/cuda/copy.h>
#include <tl_templates/cuda/copy_sm90.h>
#include <math_constants.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void sparse_mla_fwd_kernel(const int* __restrict__ Indices, const bfloat16_t* __restrict__ KV, float* __restrict__ Lse, __grid_constant__ const CUtensorMap Output_desc, __grid_constant__ const CUtensorMap Q_desc, const int* __restrict__ q_start_index_s, int batch, int seq_len, int seq_len_kv);
extern "C" __global__ void __launch_bounds__(384, 1) sparse_mla_fwd_kernel(const int* __restrict__ Indices, const bfloat16_t* __restrict__ KV, float* __restrict__ Lse, __grid_constant__ const CUtensorMap Output_desc, __grid_constant__ const CUtensorMap Q_desc, const int* __restrict__ q_start_index_s, int batch, int seq_len, int seq_len_kv) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* O_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* KV_shared = ((void*)((char*)buf_dyn_shmem + 73728));
  void* S_shared = ((void*)((char*)buf_dyn_shmem + 221184));
  void* sum_exp_shared = ((void*)((char*)buf_dyn_shmem + 229376));
  __shared__ __align__(16) uint64_t bar_q_mem[1];
  auto bar_q = reinterpret_cast<Barrier*>(bar_q_mem);
  __shared__ __align__(16) uint64_t bar_k_ready_mem[2];
  auto bar_k_ready = reinterpret_cast<Barrier*>(bar_k_ready_mem);
  __shared__ __align__(16) uint64_t bar_k_free_mem[2];
  auto bar_k_free = reinterpret_cast<Barrier*>(bar_k_free_mem);
  __shared__ __align__(16) uint64_t bar_sScale_and_sS_ready_mem[1];
  auto bar_sScale_and_sS_ready = reinterpret_cast<Barrier*>(bar_sScale_and_sS_ready_mem);
  __shared__ __align__(16) uint64_t bar_sScale_and_sS_free_mem[1];
  auto bar_sScale_and_sS_free = reinterpret_cast<Barrier*>(bar_sScale_and_sS_free_mem);
  float sumexp[2];
  float m_i[2];
  float acc_o_l[128];
  __shared__ __align__(16) signed char is_kv_valid[128];
  __shared__ __align__(16) float alpha_shared[64];
  float acc_o_r[128];
  float acc_s[32];
  float m_i_prev[2];
  float m_i_clear[2];
  float alpha_local[2];
  float sumexp_i[2];
  int indices_local = 0;
  if (tl::tl_shuffle_elect<0>()) {
    tl::prefetch_tma_descriptor(Q_desc);
    tl::prefetch_tma_descriptor(Output_desc);
  }
  if (tl::tl_shuffle_elect<0>()) {
    bar_q[0].init(384);
    bar_k_ready[0].init(128);
    bar_k_ready[1].init(128);
    bar_k_free[0].init(256);
    bar_k_free[1].init(256);
    bar_sScale_and_sS_ready[0].init(256);
    bar_sScale_and_sS_free[0].init(256);
  }
  tl::fence_barrier_init();
  __syncthreads();
  int q_i = ((((int)blockIdx.x) >> 1) + q_start_index_s[0]);
  if (tl::tl_shuffle_elect<384>()) {
    bar_q[0].expect_transaction(73728);
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
      tl::tma_load(Q_desc, bar_q[0], (&(((bfloat16_t*)O_shared)[(i * 4096)])), (i * 64), ((((int)blockIdx.x) & 1) * 64), (((int)blockIdx.x) >> 1), ((int)blockIdx.y));
    }
  }
  bar_q[0].arrive();
  __syncthreads();
  if (((int)threadIdx.x) < 128) {
    tl::warpgroup_reg_alloc<240>();
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float2*)(sumexp + 0) = make_float2(broadcast_var, broadcast_var);
    float broadcast_var_1 = -0x1p+30f/*-1.073742e+09*/;
    *(float2*)(m_i + 0) = make_float2(broadcast_var_1, broadcast_var_1);
    #pragma unroll
    for (int i_1 = 0; i_1 < 32; ++i_1) {
      float broadcast_var_2 = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(acc_o_l + (i_1 * 4)) = make_float4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
    }
    bar_q[0].wait(0);
    for (int i_i = 0; i_i < 16; ++i_i) {
      #pragma unroll
      for (int stage = 0; stage < 2; ++stage) {
        bar_k_ready[stage].wait((i_i & 1));
        #pragma unroll
        for (int i_2 = 0; i_2 < 32; ++i_2) {
          float condval;
          if (((bool)is_kv_valid[((((stage * 64) + ((i_2 >> 2) * 8)) + ((((int)threadIdx.x) & 3) * 2)) + (i_2 & 1))])) {
            condval = 0x0p+0f/*0.000000e+00*/;
          } else {
            condval = -CUDART_INF_F;
          }
          acc_s[i_2] = condval;
        }
        {
          tl::GmmaDescriptor desc_a;
          tl::GmmaDescriptor desc_b;
          tl::initialize_wgmma_descriptor<1, 1, 64>(desc_a, (&(((bfloat16_t*)O_shared)[0])));
          tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b, (&(((bfloat16_t*)KV_shared)[0])));
          tl::increase_descriptor_offset<int>(desc_b, (stage * 73728));
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_s + 0), 32);
          tl::warpgroup_arrive();
          #pragma unroll
          for (int ki = 0; ki < 16; ++ki) {
            tl::wgmma_ss<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 64, 64, 16, false, false, 1, 1>(uint64_t(desc_a + ((((ki >> 2) * 8192) + ((ki & 3) * 32)) >> 4)), uint64_t(desc_b + ((((ki >> 2) * 8192) + ((ki & 3) * 32)) >> 4)), ((uint32_t*)(acc_s + 0)), 1);
          }
          tl::warpgroup_commit_batch();
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_s + 0), 32);
        }
        {
          tl::GmmaDescriptor desc_a_1;
          tl::GmmaDescriptor desc_b_1;
          tl::initialize_wgmma_descriptor<1, 1, 64>(desc_a_1, ((void*)((char*)(&(((bfloat16_t*)O_shared)[0])) + 32768)));
          tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b_1, (&(((bfloat16_t*)KV_shared)[0])));
          tl::increase_descriptor_offset<int>(desc_b_1, ((stage * 73728) + 32768));
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_s + 0), 32);
          tl::warpgroup_arrive();
          #pragma unroll
          for (int ki_1 = 0; ki_1 < 16; ++ki_1) {
            tl::wgmma_ss<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 64, 64, 16, false, false, 1, 1>(uint64_t(desc_a_1 + ((((ki_1 >> 2) * 8192) + ((ki_1 & 3) * 32)) >> 4)), uint64_t(desc_b_1 + ((((ki_1 >> 2) * 8192) + ((ki_1 & 3) * 32)) >> 4)), ((uint32_t*)(acc_s + 0)), 1);
          }
          tl::warpgroup_commit_batch();
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_s + 0), 32);
        }
        {
          tl::GmmaDescriptor desc_a_2;
          tl::GmmaDescriptor desc_b_2;
          tl::initialize_wgmma_descriptor<1, 1, 64>(desc_a_2, ((void*)((char*)(&(((bfloat16_t*)O_shared)[0])) + 65536)));
          tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b_2, (&(((bfloat16_t*)KV_shared)[0])));
          tl::increase_descriptor_offset<int>(desc_b_2, ((stage * 73728) + 65536));
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_s + 0), 32);
          tl::warpgroup_arrive();
          #pragma unroll
          for (int ki_2 = 0; ki_2 < 4; ++ki_2) {
            tl::wgmma_ss<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 64, 64, 16, false, false, 1, 1>(uint64_t(desc_a_2 + ((ki_2 * 32) >> 4)), uint64_t(desc_b_2 + ((ki_2 * 32) >> 4)), ((uint32_t*)(acc_s + 0)), 1);
          }
          tl::warpgroup_commit_batch();
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_s + 0), 32);
        }
        tl::wait_wgmma<0>();
        if ((0 < i_i) || (0 < stage)) {
          bar_sScale_and_sS_free[0].arrive();
          bar_sScale_and_sS_free[0].wait(((((i_i * 2) + stage) & 1) ^ 1));
        }
        *(float2*)(m_i_prev + 0) = *(float2*)(m_i + 0);
        #pragma unroll
        for (int i_3 = 0; i_3 < 2; ++i_3) {
          m_i_clear[i_3] = -CUDART_INF_F;
          #pragma unroll
          for (int rv = 0; rv < 16; ++rv) {
            m_i_clear[i_3] = max(m_i_clear[i_3], acc_s[((((rv & 7) * 4) + (i_3 * 2)) + (rv >> 3))]);
          }
          m_i_clear[i_3] = tl::AllReduce<tl::MaxOp, 4, 1, 0, tl::NamedBarrier<128>>::run(m_i_clear[i_3]);
          m_i[i_3] = max(m_i[i_3], m_i_clear[i_3]);
        }
        float2 __1;
          float2 v_ = *(float2*)(m_i + 0);
          float2 v__1 = *(float2*)(m_i_prev + 0);
          __1.x = max(v_.x, v__1.x);
          __1.y = max(v_.y, v__1.y);
        *(float2*)(m_i + 0) = __1;
        float broadcast_var_3 = 0x1.ec709dbe8903ep-5f/*6.011229e-02*/;
        float2 __2;
        float2 __3;
          float2 __4;
            float2 v__2 = *(float2*)(m_i_prev + 0);
            float2 v__3 = *(float2*)(m_i + 0);
            __4.x = (v__2.x-v__3.x);
            __4.y = (v__2.y-v__3.y);
          float2 v__4 = make_float2(broadcast_var_3, broadcast_var_3);
          __3.x = (__4.x*v__4.x);
          __3.y = (__4.y*v__4.y);
        __2.x = exp2f(__3.x);
        __2.y = exp2f(__3.y);
        *(float2*)(alpha_local + 0) = __2;
        #pragma unroll
        for (int i_4 = 0; i_4 < 16; ++i_4) {
          float broadcast_var_4 = 0x1.ec709dbe8903ep-5f/*6.011229e-02*/;
          float2 __5;
          float2 __6;
            float2 __7;
              float2 v__5 = *(float2*)(acc_s + (i_4 * 2));
              float2 v__6 = make_float2(broadcast_var_4, broadcast_var_4);
              __7.x = (v__5.x*v__6.x);
              __7.y = (v__5.y*v__6.y);
            float2 v__7 = make_float2((m_i[(i_4 & 1)] * 0x1.ec709dbe8903ep-5f/*6.011229e-02*/), (m_i[(i_4 & 1)] * 0x1.ec709dbe8903ep-5f/*6.011229e-02*/));
            __6.x = (__7.x-v__7.x);
            __6.y = (__7.y-v__7.y);
          __5.x = exp2f(__6.x);
          __5.y = exp2f(__6.y);
          *(float2*)(acc_s + (i_4 * 2)) = __5;
        }
        #pragma unroll
        for (int i_5 = 0; i_5 < 2; ++i_5) {
          sumexp_i[i_5] = 0x0p+0f/*0.000000e+00*/;
          #pragma unroll
          for (int rv_1 = 0; rv_1 < 16; ++rv_1) {
            sumexp_i[i_5] = (sumexp_i[i_5] + acc_s[((((rv_1 & 7) * 4) + (i_5 * 2)) + (rv_1 >> 3))]);
          }
          sumexp_i[i_5] = tl::AllReduce<tl::SumOp, 4, 1, 0, tl::NamedBarrier<128>>::run(sumexp_i[i_5]);
        }
        float2 __8;
          float2 __9;
            float2 v__8 = *(float2*)(sumexp + 0);
            float2 v__9 = *(float2*)(alpha_local + 0);
            __9.x = (v__8.x*v__9.x);
            __9.y = (v__8.y*v__9.y);
          float2 v__10 = *(float2*)(sumexp_i + 0);
          __8.x = (__9.x+v__10.x);
          __8.y = (__9.y+v__10.y);
        *(float2*)(sumexp + 0) = __8;
        #pragma unroll
        for (int i_6 = 0; i_6 < 64; ++i_6) {
          float2 __10;
            float2 v__11 = *(float2*)(acc_o_l + (i_6 * 2));
            float2 v__12 = make_float2(alpha_local[(i_6 & 1)], alpha_local[(i_6 & 1)]);
            __10.x = (v__11.x*v__12.x);
            __10.y = (v__11.y*v__12.y);
          *(float2*)(acc_o_l + (i_6 * 2)) = __10;
        }
        if ((((int)threadIdx.x) % 4) == 0) {
          #pragma unroll
          for (int i_7 = 0; i_7 < 2; ++i_7) {
            alpha_shared[((((((int)threadIdx.x) >> 5) * 16) + (i_7 * 8)) + ((((int)threadIdx.x) & 31) >> 2))] = alpha_local[i_7];
          }
        }
        tl::__sync_thread_partial(3, 128);
        #pragma unroll
        for (int i_8 = 0; i_8 < 4; ++i_8) {
          tl::ptx_stmatrix_m8n8_x4((&(((bfloat16_t*)S_shared)[((((((((int)threadIdx.x) >> 5) * 1024) + ((((int)threadIdx.x) & 15) * 64)) + (((((((int)threadIdx.x) & 7) >> 2) + (i_8 >> 1)) & 1) * 32)) + (((((((int)threadIdx.x) & 3) >> 1) + (i_8 & 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 31) >> 4) + (((int)threadIdx.x) & 1)) & 1) * 8))])), __pack_half2(((bfloat16_t)acc_s[(i_8 * 8)]), ((bfloat16_t)acc_s[((i_8 * 8) + 1)])), __pack_half2(((bfloat16_t)acc_s[((i_8 * 8) + 2)]), ((bfloat16_t)acc_s[((i_8 * 8) + 3)])), __pack_half2(((bfloat16_t)acc_s[((i_8 * 8) + 4)]), ((bfloat16_t)acc_s[((i_8 * 8) + 5)])), __pack_half2(((bfloat16_t)acc_s[((i_8 * 8) + 6)]), ((bfloat16_t)acc_s[((i_8 * 8) + 7)])));
        }
        {
          tl::GmmaDescriptor desc_a_3;
          tl::GmmaDescriptor desc_b_3;
          tl::__sync_thread_partial(3, 128);
          tl::initialize_wgmma_descriptor<1, 1, 64>(desc_a_3, (&(((bfloat16_t*)S_shared)[0])));
          tl::initialize_wgmma_descriptor<1, 512, 64>(desc_b_3, (&(((bfloat16_t*)KV_shared)[0])));
          tl::increase_descriptor_offset<int>(desc_b_3, (stage * 73728));
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_o_l + 0), 128);
          tl::warpgroup_arrive();
          tl::fence_proxy_async();
          #pragma unroll
          for (int ki_3 = 0; ki_3 < 4; ++ki_3) {
            tl::wgmma_ss<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 64, 256, 16, false, true, 1, 1>(uint64_t(desc_a_3 + ((ki_3 * 32) >> 4)), uint64_t(desc_b_3 + ((ki_3 * 2048) >> 4)), ((uint32_t*)(acc_o_l + 0)), 1);
          }
          tl::warpgroup_commit_batch();
          tl::warpgroup_wait<0>();
          tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_o_l + 0), 128);
        }
        bar_sScale_and_sS_ready[0].arrive();
        bar_k_free[stage].arrive();
      }
    }
    tl::__sync_thread_partial(3, 128);
    if ((((int)threadIdx.x) % 4) == 0) {
      #pragma unroll
      for (int i_9 = 0; i_9 < 2; ++i_9) {
        ((float*)sum_exp_shared)[((((((int)threadIdx.x) >> 5) * 16) + (i_9 * 8)) + ((((int)threadIdx.x) & 31) >> 2))] = sumexp[i_9];
      }
    }
    #pragma unroll
    for (int i_10 = 0; i_10 < 64; ++i_10) {
      float2 __11;
        float2 v__13 = *(float2*)(acc_o_l + (i_10 * 2));
        float2 v__14 = make_float2(sumexp[(i_10 & 1)], sumexp[(i_10 & 1)]);
        __11.x = (v__13.x/v__14.x);
        __11.y = (v__13.y/v__14.y);
      *(float2*)(acc_o_l + (i_10 * 2)) = __11;
    }
    float broadcast_var_5 = 0x1.ec709dbe8903ep-5f/*6.011229e-02*/;
    float2 __12;
      float2 __13;
      float2 v__15 = *(float2*)(sumexp + 0);
      __13.x = log2f(v__15.x);
      __13.y = log2f(v__15.y);
      float2 __14;
        float2 v__16 = *(float2*)(m_i + 0);
        float2 v__17 = make_float2(broadcast_var_5, broadcast_var_5);
        __14.x = (v__16.x*v__17.x);
        __14.y = (v__16.y*v__17.y);
      __12.x = (__13.x+__14.x);
      __12.y = (__13.y+__14.y);
    *(float2*)(sumexp + 0) = __12;
    if ((((int)threadIdx.x) % 4) == 0) {
      #pragma unroll
      for (int i_11 = 0; i_11 < 2; ++i_11) {
        Lse[((((((((int64_t)((int)blockIdx.y)) * ((int64_t)seq_len)) * (int64_t)128) + (((int64_t)((int)blockIdx.x)) * (int64_t)64)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)5) * (int64_t)16)) + (((int64_t)i_11) * (int64_t)8)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)2))] = sumexp[i_11];
      }
    }
    tl::__sync_thread_partial(3, 128);
    #pragma unroll
    for (int i_12 = 0; i_12 < 64; ++i_12) {
      bfloat16_t O_shared_local_cast[2];
      uint1 __15;
      float2 v__18 = *(float2*)(acc_o_l + (i_12 * 2));
      (reinterpret_cast<__nv_bfloat162*>(&__15))[0] = __float22bfloat162_rn(((float2*)(&v__18))[0]);
      *(uint1*)(O_shared_local_cast + 0) = __15;
      *(uint1*)(((bfloat16_t*)O_shared) + (((((((((i_12 >> 4) * 4096) + ((((int)threadIdx.x) >> 5) * 1024)) + ((i_12 & 1) * 512)) + (((((int)threadIdx.x) & 31) >> 2) * 64)) + (((((((int)threadIdx.x) & 31) >> 4) + ((i_12 & 15) >> 3)) & 1) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + ((i_12 & 7) >> 2)) & 1) * 16)) + (((((((int)threadIdx.x) & 7) >> 2) + ((i_12 & 3) >> 1)) & 1) * 8)) + ((((int)threadIdx.x) & 3) * 2))) = *(uint1*)(O_shared_local_cast + 0);
    }
    tl::__sync_thread_partial(3, 128);
    if (tl::tl_shuffle_elect<128>()) {
      tl::fence_proxy_async();
      #pragma unroll
      for (int i_13 = 0; i_13 < 4; ++i_13) {
        tl::tma_store(Output_desc, (&(((bfloat16_t*)O_shared)[(i_13 * 4096)])), (i_13 * 64), ((((int)blockIdx.x) & 1) * 64), (((int)blockIdx.x) >> 1), ((int)blockIdx.y));
      }
      tl::tma_store_arrive();
      tl::tma_store_wait<0, true>();
    }
  } else {
    if (((int)threadIdx.x) < 256) {
      tl::warpgroup_reg_alloc<168>();
      #pragma unroll
      for (int i_14 = 0; i_14 < 32; ++i_14) {
        float broadcast_var_6 = 0x0p+0f/*0.000000e+00*/;
        *(float4*)(acc_o_r + (i_14 * 4)) = make_float4(broadcast_var_6, broadcast_var_6, broadcast_var_6, broadcast_var_6);
      }
      for (int i_i_1 = 0; i_i_1 < 16; ++i_i_1) {
        #pragma unroll
        for (int stage_1 = 0; stage_1 < 2; ++stage_1) {
          bar_sScale_and_sS_ready[0].arrive();
          bar_sScale_and_sS_ready[0].wait((((i_i_1 * 2) + stage_1) & 1));
          #pragma unroll
          for (int i_15 = 0; i_15 < 64; ++i_15) {
            float2 __16;
              float2 v__19 = *(float2*)(acc_o_r + (i_15 * 2));
              float2 v__20 = make_float2(alpha_shared[(((((((int)threadIdx.x) >> 5) * 16) + ((i_15 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) - 64)], alpha_shared[(((((((int)threadIdx.x) >> 5) * 16) + ((i_15 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) - 64)]);
              __16.x = (v__19.x*v__20.x);
              __16.y = (v__19.y*v__20.y);
            *(float2*)(acc_o_r + (i_15 * 2)) = __16;
          }
          {
            tl::GmmaDescriptor desc_a_4;
            tl::GmmaDescriptor desc_b_4;
            tl::initialize_wgmma_descriptor<1, 1, 64>(desc_a_4, (&(((bfloat16_t*)S_shared)[0])));
            tl::initialize_wgmma_descriptor<1, 512, 64>(desc_b_4, (&(((bfloat16_t*)KV_shared)[0])));
            tl::increase_descriptor_offset<int>(desc_b_4, ((stage_1 * 73728) + 32768));
            tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_o_r + 0), 128);
            tl::warpgroup_arrive();
            #pragma unroll
            for (int ki_4 = 0; ki_4 < 4; ++ki_4) {
              tl::wgmma_ss<tl::DataType::kBFloat16, tl::DataType::kBFloat16, tl::DataType::kFloat32, 64, 256, 16, false, true, 1, 1>(uint64_t(desc_a_4 + ((ki_4 * 32) >> 4)), uint64_t(desc_b_4 + ((ki_4 * 2048) >> 4)), ((uint32_t*)(acc_o_r + 0)), 1);
            }
            tl::warpgroup_commit_batch();
            tl::warpgroup_wait<0>();
            tl::warpgroup_fence_operand(reinterpret_cast<float*>(acc_o_r + 0), 128);
          }
          bar_k_free[stage_1].arrive();
          if ((stage_1 < 1) || (i_i_1 < 15)) {
            bar_sScale_and_sS_free[0].arrive();
          }
        }
      }
      #pragma unroll
      for (int i_16 = 0; i_16 < 64; ++i_16) {
        float2 __17;
          float2 v__21 = *(float2*)(acc_o_r + (i_16 * 2));
          float2 v__22 = make_float2(((float*)sum_exp_shared)[(((((((int)threadIdx.x) >> 5) * 16) + ((i_16 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) - 64)], ((float*)sum_exp_shared)[(((((((int)threadIdx.x) >> 5) * 16) + ((i_16 & 1) * 8)) + ((((int)threadIdx.x) & 31) >> 2)) - 64)]);
          __17.x = (v__21.x/v__22.x);
          __17.y = (v__21.y/v__22.y);
        *(float2*)(acc_o_r + (i_16 * 2)) = __17;
      }
      tl::__sync_thread_partial(4, 128);
      #pragma unroll
      for (int i_17 = 0; i_17 < 64; ++i_17) {
        bfloat16_t O_shared_local_cast_1[2];
        uint1 __18;
        float2 v__23 = *(float2*)(acc_o_r + (i_17 * 2));
        (reinterpret_cast<__nv_bfloat162*>(&__18))[0] = __float22bfloat162_rn(((float2*)(&v__23))[0]);
        *(uint1*)(O_shared_local_cast_1 + 0) = __18;
        *(uint1*)(((bfloat16_t*)O_shared) + ((((((((((i_17 >> 4) * 4096) + ((((int)threadIdx.x) >> 5) * 1024)) + ((i_17 & 1) * 512)) + (((((int)threadIdx.x) & 31) >> 2) * 64)) + (((((((int)threadIdx.x) & 31) >> 4) + ((i_17 & 15) >> 3)) & 1) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + ((i_17 & 7) >> 2)) & 1) * 16)) + (((((((int)threadIdx.x) & 7) >> 2) + ((i_17 & 3) >> 1)) & 1) * 8)) + ((((int)threadIdx.x) & 3) * 2)) + 12288)) = *(uint1*)(O_shared_local_cast_1 + 0);
      }
      tl::__sync_thread_partial(4, 128);
      if (tl::tl_shuffle_elect<128>()) {
        tl::fence_proxy_async();
        #pragma unroll
        for (int i_18 = 0; i_18 < 4; ++i_18) {
          tl::tma_store(Output_desc, (&(((bfloat16_t*)O_shared)[((i_18 * 4096) + 16384)])), ((i_18 * 64) + 256), ((((int)blockIdx.x) & 1) * 64), (((int)blockIdx.x) >> 1), ((int)blockIdx.y));
        }
        tl::tma_store_arrive();
        tl::tma_store_wait<0, true>();
      }
    } else {
      tl::warpgroup_reg_dealloc<80>();
      for (int i_i_2 = 0; i_i_2 < 16; ++i_i_2) {
        tl::__sync_thread_partial(3, 128);
        #pragma unroll
        for (int stage_2 = 0; stage_2 < 2; ++stage_2) {
          bar_k_free[stage_2].wait(((i_i_2 & 1) ^ 1));
          for (int r = 0; r < 4; ++r) {
            indices_local = Indices[((((((((((int64_t)((int)blockIdx.x)) >> (int64_t)1) * (int64_t)2048) + ((((int64_t)((int)blockIdx.y)) * ((int64_t)seq_len)) * (int64_t)2048)) + (((int64_t)i_i_2) * (int64_t)128)) + (((int64_t)stage_2) * (int64_t)64)) + (((int64_t)r) * (int64_t)16)) + (((int64_t)((int)threadIdx.x)) >> (int64_t)3)) - (int64_t)32)];
            is_kv_valid[((((stage_2 * 64) + (r * 16)) + (((int)threadIdx.x) >> 3)) - 32)] = ((signed char)(indices_local <= q_i));
            tl::__sync_thread_partial(3, 128);
            if ((bool)is_kv_valid[((((stage_2 * 64) + (r * 16)) + (((int)threadIdx.x) >> 3)) - 32)]) {
              for (int u = 0; u < 9; ++u) {
                tl::cp_async_gs_conditional<16>((&(((bfloat16_t*)KV_shared)[((((((((stage_2 * 36864) + (u * 4096)) + (r * 1024)) + ((((int)threadIdx.x) >> 3) * 64)) + (((((((int)threadIdx.x) & 63) >> 5) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 8)) - 2048)])), (&(KV[((((((int64_t)indices_local) * (int64_t)576) + ((((int64_t)((int)blockIdx.y)) * ((int64_t)seq_len_kv)) * (int64_t)576)) + (((int64_t)u) * (int64_t)64)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)8))])), ((indices_local < seq_len_kv) && (0 <= indices_local)));
              }
            }
          }
          tl::mbarrier_cp_async_arrive_noinc(bar_k_ready[stage_2]);
        }
      }
    }
  }
}
