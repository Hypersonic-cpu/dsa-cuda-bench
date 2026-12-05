#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/atomic.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void tl_topk_impl_kernel(const int* __restrict__ ends, int* __restrict__ index, const float* __restrict__ input, const int* __restrict__ starts, int batch, int seq_len);
extern "C" __global__ void __launch_bounds__(1024, 1) tl_topk_impl_kernel(const int* __restrict__ ends, int* __restrict__ index, const float* __restrict__ input, const int* __restrict__ starts, int batch, int seq_len) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* s_histogram = ((void*)((char*)buf_dyn_shmem + 0));
  void* s_num_input = ((void*)((char*)buf_dyn_shmem + 1040));
  void* s_threshold_bin_id = ((void*)((char*)buf_dyn_shmem + 1056));
  void* s_input_idx = ((void*)((char*)buf_dyn_shmem + 1072));
  int l_new_topk = 0;
  int l_start_idx = 0;
  int l_end_idx = 0;
  int l_val = 0;
  int l_threshold_bin_id = 0;
  int l_bin_id32 = 0;
  int pos = 0;
  int l_start_pos = 0;
  int l_num_input = 0;
  int l_out_pos = 0;
  l_new_topk = 2048;
  l_start_idx = starts[((int64_t)((int)blockIdx.x))];
  l_end_idx = ends[((int64_t)((int)blockIdx.x))];
  if (((int)threadIdx.x) < 257) {
    ((int*)s_histogram)[((int)threadIdx.x)] = 0;
  }
  if (((int)threadIdx.x) < 1) {
    ((int*)s_num_input)[0] = 0;
    ((int*)s_threshold_bin_id)[0] = 0;
  }
  __syncthreads();
  for (int s = 0; s < ((seq_len + 4095) >> 12); ++s) {
    for (int j = 0; j < 4; ++j) {
      if ((((((s * 4096) + (((int)threadIdx.x) * 4)) + j) < l_end_idx) && (l_start_idx <= (((s * 4096) + (((int)threadIdx.x) * 4)) + j))) && ((((s * 4096) + (((int)threadIdx.x) * 4)) + j) < seq_len)) {
        ushort condval;
        if ((input[((((((int64_t)s) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j))] < 0x0p+0f/*0.000000e+00*/)) {
          half_t v_ = (half_t)input[((((((int64_t)s) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j))];
          condval = ((~(*(ushort *)(&(v_)))) & (ushort)65535);
        } else {
          half_t v__1 = (half_t)input[((((((int64_t)s) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j))];
          condval = ((*(ushort *)(&(v__1))) | (ushort)32768);
        }
        ushort condval_1;
        if ((input[((((((int64_t)s) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j))] < 0x0p+0f/*0.000000e+00*/)) {
          half_t v__2 = (half_t)input[((((((int64_t)s) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j))];
          condval_1 = ((~(*(ushort *)(&(v__2)))) & (ushort)65535);
        } else {
          half_t v__3 = (half_t)input[((((((int64_t)s) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j))];
          condval_1 = ((*(ushort *)(&(v__3))) | (ushort)32768);
        }
        AtomicAdd((&(((int*)s_histogram)[((int)(condval_1 >> (ushort)8))])), 1);
      }
    }
  }
  __syncthreads();
  if (((int)threadIdx.x) < 256) {
    for (int i = 0; i < 8; ++i) {
      tl::__sync_thread_partial(3, 256);
      if ((((int)threadIdx.x) + (1 << i)) < 256) {
        l_val = (((int*)s_histogram)[((int)threadIdx.x)] + ((int*)s_histogram)[(((int)threadIdx.x) + (1 << i))]);
      }
      tl::__sync_thread_partial(3, 256);
      if ((((int)threadIdx.x) + (1 << i)) < 256) {
        ((int*)s_histogram)[((int)threadIdx.x)] = l_val;
      }
    }
    tl::__sync_thread_partial(3, 256);
    if ((l_new_topk <= ((int*)s_histogram)[((int)threadIdx.x)]) && (((int*)s_histogram)[(((int)threadIdx.x) + 1)] < l_new_topk)) {
      ((int*)s_threshold_bin_id)[0] = ((int)threadIdx.x);
    }
  }
  __syncthreads();
  l_threshold_bin_id = ((int*)s_threshold_bin_id)[0];
  l_new_topk = (l_new_topk - ((int*)s_histogram)[(((int64_t)l_threshold_bin_id) + (int64_t)1)]);
  __syncthreads();
  for (int s_1 = 0; s_1 < ((seq_len + 4095) >> 12); ++s_1) {
    __syncthreads();
    for (int j_1 = 0; j_1 < 4; ++j_1) {
      if ((((((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1) < l_end_idx) && (l_start_idx <= (((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1))) && ((((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1) < seq_len)) {
        ushort condval_2;
        if ((input[((((((int64_t)s_1) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j_1))] < 0x0p+0f/*0.000000e+00*/)) {
          half_t v__4 = (half_t)input[((((((int64_t)s_1) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j_1))];
          condval_2 = ((~(*(ushort *)(&(v__4)))) & (ushort)65535);
        } else {
          half_t v__5 = (half_t)input[((((((int64_t)s_1) * (int64_t)4096) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)) + (((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len))) + ((int64_t)j_1))];
          condval_2 = ((*(ushort *)(&(v__5))) | (ushort)32768);
        }
        l_bin_id32 = ((int)(condval_2 >> (ushort)8));
      }
      if ((((((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1) < l_end_idx) && (l_start_idx <= (((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1))) && ((((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1) < seq_len)) {
        if (l_threshold_bin_id < l_bin_id32) {
          pos = AtomicAddRet((&(((int*)s_histogram)[(((int64_t)l_bin_id32) + (int64_t)1)])), 1);
          if (0 <= pos) {
            if (pos < 2048) {
              index[((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + ((int64_t)pos))] = (((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1);
            }
          }
        } else {
          if ((l_bin_id32 == l_threshold_bin_id) && (0 < l_new_topk)) {
            pos = AtomicAddRet((&(((int*)s_num_input)[0])), 1);
          }
          if ((l_bin_id32 == l_threshold_bin_id) && (0 < l_new_topk)) {
            ((int*)s_input_idx)[pos] = (((s_1 * 4096) + (((int)threadIdx.x) * 4)) + j_1);
          }
        }
      }
    }
  }
  for (int round_1 = 0; round_1 < 4; ++round_1) {
    if (l_new_topk <= 0) {
      break;;
    }
    l_start_pos = (2048 - l_new_topk);
    __syncthreads();
    if (((int)threadIdx.x) < 257) {
      ((int*)s_histogram)[((int)threadIdx.x)] = 0;
    }
    if (((int)threadIdx.x) == 0) {
      ((int*)s_num_input)[((round_1 & 1) ^ 1)] = 0;
    }
    __syncthreads();
    l_num_input = ((int*)s_num_input)[(round_1 & 1)];
    for (int s_2 = 0; s_2 < ((l_num_input + 1023) >> 10); ++s_2) {
      if (((s_2 * 1024) + ((int)threadIdx.x)) < l_num_input) {
        float condval_4;
        if (((0 <= ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]) && (((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))] < seq_len))) {
          condval_4 = input[((((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len)) + ((int64_t)((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]))];
        } else {
          condval_4 = 0x0p+0f/*0.000000e+00*/;
        }
        uint condval_3;
        if ((condval_4 < 0x0p+0f/*0.000000e+00*/)) {
          float condval_5;
          if (((0 <= ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]) && (((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))] < seq_len))) {
            condval_5 = input[((((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len)) + ((int64_t)((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]))];
          } else {
            condval_5 = 0x0p+0f/*0.000000e+00*/;
          }
          float _reinterpret_tmp = condval_5;
          condval_3 = ((~(*(uint *)(&(_reinterpret_tmp)))) & (uint)4294967295);
        } else {
          float condval_6;
          if (((0 <= ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]) && (((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))] < seq_len))) {
            condval_6 = input[((((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len)) + ((int64_t)((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_2) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]))];
          } else {
            condval_6 = 0x0p+0f/*0.000000e+00*/;
          }
          float _reinterpret_tmp_1 = condval_6;
          condval_3 = ((*(uint *)(&(_reinterpret_tmp_1))) | (uint)2147483648);
        }
        l_bin_id32 = ((int)((condval_3 >> ((uint)(24 - (round_1 * 8)))) & (uint)255));
      }
      if (((s_2 * 1024) + ((int)threadIdx.x)) < l_num_input) {
        AtomicAdd((&(((int*)s_histogram)[l_bin_id32])), 1);
      }
    }
    __syncthreads();
    if (((int)threadIdx.x) < 256) {
      for (int i_1 = 0; i_1 < 8; ++i_1) {
        tl::__sync_thread_partial(3, 256);
        if ((((int)threadIdx.x) + (1 << i_1)) < 256) {
          l_val = (((int*)s_histogram)[((int)threadIdx.x)] + ((int*)s_histogram)[(((int)threadIdx.x) + (1 << i_1))]);
        }
        tl::__sync_thread_partial(3, 256);
        if ((((int)threadIdx.x) + (1 << i_1)) < 256) {
          ((int*)s_histogram)[((int)threadIdx.x)] = l_val;
        }
      }
      tl::__sync_thread_partial(3, 256);
      if ((l_new_topk <= ((int*)s_histogram)[((int)threadIdx.x)]) && (((int*)s_histogram)[(((int)threadIdx.x) + 1)] < l_new_topk)) {
        ((int*)s_threshold_bin_id)[0] = ((int)threadIdx.x);
      }
    }
    __syncthreads();
    l_threshold_bin_id = ((int*)s_threshold_bin_id)[0];
    l_new_topk = (l_new_topk - ((int*)s_histogram)[(((int64_t)l_threshold_bin_id) + (int64_t)1)]);
    __syncthreads();
    for (int s_3 = 0; s_3 < ((l_num_input + 1023) >> 10); ++s_3) {
      __syncthreads();
      if (((s_3 * 1024) + ((int)threadIdx.x)) < l_num_input) {
        float condval_8;
        if (((0 <= ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]) && (((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))] < seq_len))) {
          condval_8 = input[((((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len)) + ((int64_t)((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]))];
        } else {
          condval_8 = 0x0p+0f/*0.000000e+00*/;
        }
        uint condval_7;
        if ((condval_8 < 0x0p+0f/*0.000000e+00*/)) {
          float condval_9;
          if (((0 <= ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]) && (((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))] < seq_len))) {
            condval_9 = input[((((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len)) + ((int64_t)((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]))];
          } else {
            condval_9 = 0x0p+0f/*0.000000e+00*/;
          }
          float _reinterpret_tmp_2 = condval_9;
          condval_7 = ((~(*(uint *)(&(_reinterpret_tmp_2)))) & (uint)4294967295);
        } else {
          float condval_10;
          if (((0 <= ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]) && (((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))] < seq_len))) {
            condval_10 = input[((((int64_t)((int)blockIdx.x)) * ((int64_t)seq_len)) + ((int64_t)((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]))];
          } else {
            condval_10 = 0x0p+0f/*0.000000e+00*/;
          }
          float _reinterpret_tmp_3 = condval_10;
          condval_7 = ((*(uint *)(&(_reinterpret_tmp_3))) | (uint)2147483648);
        }
        l_bin_id32 = ((int)((condval_7 >> ((uint)(24 - (round_1 * 8)))) & (uint)255));
      }
      if (((s_3 * 1024) + ((int)threadIdx.x)) < l_num_input) {
        if (l_threshold_bin_id < l_bin_id32) {
          pos = (AtomicAddRet((&(((int*)s_histogram)[(((int64_t)l_bin_id32) + (int64_t)1)])), 1) + l_start_pos);
          if (0 <= pos) {
            if (pos < 2048) {
              index[((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + ((int64_t)pos))] = ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))];
            }
          }
        } else {
          if ((l_bin_id32 == l_threshold_bin_id) && (0 < l_new_topk)) {
            if (round_1 == 3) {
              l_out_pos = (AtomicAddRet((&(((int*)s_histogram)[(((int64_t)l_bin_id32) + (int64_t)1)])), 1) + l_start_pos);
              if (l_out_pos < 2048) {
                if (0 <= l_out_pos) {
                  if (l_out_pos < 2048) {
                    index[((((int64_t)((int)blockIdx.x)) * (int64_t)2048) + ((int64_t)l_out_pos))] = ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))];
                  }
                }
              }
            } else {
              pos = AtomicAddRet((&(((int*)s_num_input)[((round_1 & 1) ^ 1)])), 1);
              ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) ^ (int64_t)1) * (int64_t)4096) + ((int64_t)pos))] = ((int*)s_input_idx)[((((((int64_t)round_1) & (int64_t)1) * (int64_t)4096) + (((int64_t)s_3) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))];
            }
          }
        }
      }
    }
  }
}
