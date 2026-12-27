#include "launchers.h"
#include "kernel_abi.cuh"

#include <tuple>
#include <type_traits>

namespace dsa {
namespace {

template <unsigned Rank>
void encode(CUtensorMap& result, CUtensorMapDataType type, const void* ptr,
            const cuuint64_t (&shape)[Rank], const cuuint64_t (&strides)[Rank - 1],
            const cuuint32_t (&tile)[Rank], const char* name) {
    cuuint32_t steps[Rank];
    for (auto& step : steps)
        step = 1;
    check_driver(
        cuTensorMapEncodeTiled(&result, type, Rank, const_cast<void*>(ptr),
                               shape, strides, tile, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
        name);
}

template <class... Params, class... Args>
void launch(void (*kernel)(Params...), const char* name, dim3 grid, int threads, int smem,
            cudaStream_t stream, const Args&... args) {
    static_assert(std::is_same_v<std::tuple<Params...>, std::tuple<Args...>>);
    void* parameters[] = {const_cast<void*>(static_cast<const void*>(&args))...};
    check_cuda(cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid, dim3(threads),
                               parameters, smem, stream), name);
}

}  // namespace

TensorMaps prepare_index_maps(const Pipeline& io) {
    const auto queries = static_cast<cuuint64_t>(io.shape.queries);
    const auto keys = static_cast<cuuint64_t>(io.shape.keys);
    const auto batch = static_cast<cuuint64_t>(io.shape.batch);
    TensorMaps maps{};
    const cuuint64_t stride[] = {index_dim};
    const cuuint64_t k_shape[] = {index_dim, keys};
    const cuuint64_t q_shape[] = {index_dim, queries * index_heads};
    const cuuint32_t k_tile[] = {index_dim, 256};
    const cuuint32_t q_tile[] = {index_dim, 128};
    maps.index.resize(batch);
    for (size_t b = 0; b < batch; ++b) {
        encode(maps.index[b].k, CU_TENSOR_MAP_DATA_TYPE_UINT8,
               io.index_k + b * keys * index_dim, k_shape, stride, k_tile, "encode IndexK TMA");
        encode(maps.index[b].q, CU_TENSOR_MAP_DATA_TYPE_UINT8,
               io.index_q + b * queries * index_heads * index_dim, q_shape, stride,
               q_tile, "encode IndexQ TMA");
    }
    return maps;
}

TensorMaps prepare_launch(const Pipeline& io, bool consumer_only, bool per_request) {
    const auto queries = static_cast<cuuint64_t>(io.shape.queries);
    const auto keys = static_cast<cuuint64_t>(io.shape.keys);
    const auto batch = static_cast<cuuint64_t>(io.shape.batch);
    TensorMaps maps{};
    if (!consumer_only) {
        if (per_request)
            maps = prepare_index_maps(io);
        check_cuda(cudaFuncSetAttribute(mqa_attn_return_logits_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        generated::indexer_smem), "set Indexer shared memory");
        check_cuda(cudaFuncSetAttribute(tl_topk_impl_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        generated::topk_smem), "set Top-K shared memory");
    }

    const cuuint32_t mla_tile[] = {64, 64, 1, 1};
    const cuuint64_t q_shape[] = {qk_dim, heads, queries, batch};
    const cuuint64_t output_shape[] = {latent_dim, heads, queries, batch};
    const cuuint64_t q_strides[] = {2 * qk_dim, 2 * qk_dim * heads, 2 * qk_dim * heads * queries};
    const cuuint64_t output_strides[] = {2 * latent_dim, 2 * latent_dim * heads,
                                       2 * latent_dim * heads * queries};
    encode(maps.mla_q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, io.mla_q, q_shape, q_strides,
           mla_tile, "encode MLA Q TMA");
    encode(maps.mla_output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, io.output, output_shape,
           output_strides, mla_tile, "encode MLA output TMA");
    check_cuda(cudaFuncSetAttribute(sparse_mla_fwd_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    generated::sparse_mla_smem), "set Sparse MLA shared memory");
    return maps;
}

void launch_indexer(const Pipeline& io, const TensorMaps& maps, size_t b, cudaStream_t stream) {
    // The upstream Indexer takes one KV matrix. Keep selector indices local to each request.
    const size_t row = b * io.shape.queries;
    launch(mqa_attn_return_logits_kernel, "launch FP8 Indexer", dim3((io.shape.queries + 1) / 2),
           generated::indexer_threads, generated::indexer_smem, stream,
           io.ends + row, io.starts + row, io.key_scale + b * io.shape.keys,
           maps.index[b].k, maps.index[b].q, io.logits + row * io.shape.keys,
           io.weights + row * index_heads, io.shape.queries, io.shape.keys);
}

void launch_clean_logits(const Pipeline& io, cudaStream_t stream) {
    launch(clean_logits__kernel, "launch Clean Logits", dim3(io.shape.rows()),
           generated::clean_logits_threads, generated::clean_logits_smem, stream,
           io.ends, io.starts, io.logits, io.shape.rows(), io.shape.keys);
}

void launch_topk(const Pipeline& io, cudaStream_t stream) {
    check_cuda(cudaMemsetAsync(io.indices, 0, size_t(io.shape.rows()) * topk * sizeof(int32_t), stream),
               "initialize Top-K indices");
    launch(tl_topk_impl_kernel, "launch Radix Top-K", dim3(io.shape.rows()),
           generated::topk_threads, generated::topk_smem, stream,
           io.ends, io.indices, static_cast<const float*>(io.logits),
           io.starts, io.shape.rows(), io.shape.keys);
}

void launch_sparse_mla(const Pipeline& io, const TensorMaps& maps, cudaStream_t stream) {
    launch(sparse_mla_fwd_kernel, "launch Pipelined Sparse MLA", dim3(2 * io.shape.queries, io.shape.batch),
           generated::sparse_mla_threads, generated::sparse_mla_smem, stream,
           static_cast<const int32_t*>(io.indices),
           reinterpret_cast<const bfloat16_t*>(io.mla_kv), io.lse,
           maps.mla_output, maps.mla_q, io.q_start, io.shape.batch, io.shape.queries, io.shape.keys);
}

}  // namespace dsa
