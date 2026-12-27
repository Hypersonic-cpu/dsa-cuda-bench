#include "paged_indexer.h"
#include <deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <random>

namespace dsa {
namespace {
// Match DeepGEMM's SM90 paged MQA specialization for one decode token.
constexpr auto kernel = deep_gemm::sm90_fp8_paged_mqa_logits<
    1, index_heads, index_dim, page_tokens, true, false, 3, 3, split_tokens, 128, 512, float>;
constexpr int pipe_bytes = 3 * (index_dim * page_tokens + 1024) + 1024;
constexpr int shared_bytes = 5 * pipe_bytes + 4 * 2 * 8 + 4;

void encode(CUtensorMap& map, const void* ptr, unsigned rows, unsigned blocks = 0,
            bool scale = false) {
    const cuuint64_t shape[] = {scale ? 64u : 128u, rows, blocks};
    const cuuint64_t strides[] = {scale ? page_bytes : 128u, page_bytes};
    const cuuint32_t tile[] = {scale ? 64u : 128u, scale ? 1u : 64u, 1};
    const cuuint32_t steps[] = {1, 1, 1};
    check_driver(cuTensorMapEncodeTiled(&map, scale ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 :
        CU_TENSOR_MAP_DATA_TYPE_UINT8, blocks ? 3 : 2, const_cast<void*>(ptr),
        shape, strides, tile, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        scale ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "paged TMA");
}

__global__ void compact(const float* src, float* dst, int keys, unsigned stride) {
    for (int i = threadIdx.x; i < keys; i += blockDim.x)
        dst[size_t(blockIdx.x)*keys+i] = src[size_t(blockIdx.x)*stride+i];
}
}

void PagedIndexer::prepare(const Pipeline& io, const HostInputs& host, uint8_t* cache, uint32_t seed) {
    const unsigned batch = io.shape.batch;
    const size_t keys = io.shape.keys;
    const unsigned blocks = batch * pages;
    std::vector<uint8_t> packed(size_t(blocks) * page_bytes);
    std::vector<uint32_t> ids(blocks), meta(2 * (sms + 1));
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), std::mt19937(seed));
    for (unsigned i = 0; i < blocks; ++i) {
        const size_t start = (i % pages) * page_tokens;
        const size_t n = std::min<size_t>(page_tokens, keys - start);
        const size_t token = (i / pages) * keys + start;
        auto* out = packed.data() + size_t(ids[i]) * page_bytes;
        std::memcpy(out, host.index_k.data() + token * index_dim, n * index_dim);
        std::memcpy(out + page_tokens * index_dim, host.key_scale.data() + token, n * sizeof(float));
    }
    // Uniform contexts reduce the upstream prefix-sum search to div/mod.
    // Assign remainder segments to the last SMs, including when total < sms.
    const unsigned splits = (host.ends[0] + split_tokens - 1) / split_tokens;
    const size_t total = size_t(batch) * splits;
    const unsigned pivot = sms - total % sms;
    for (unsigned sm = 0; sm <= sms; ++sm) {
        const size_t first = sm * (total / sms) + (sm > pivot ? sm - pivot : 0);
        meta[2*sm] = first / splits;
        meta[2*sm+1] = first % splits;
    }
    check_cuda(cudaMemcpy(cache, packed.data(), packed.size(), cudaMemcpyHostToDevice), "upload paged K");
    check_cuda(cudaMemcpy(table, ids.data(), ids.size()*4, cudaMemcpyHostToDevice), "upload page IDs");
    check_cuda(cudaMemcpy(schedule, meta.data(), meta.size()*4, cudaMemcpyHostToDevice), "upload schedule");
    encode(q, io.index_q, batch * index_heads);
    encode(kv, cache, page_tokens, blocks);
    encode(scales, cache + page_tokens * index_dim, blocks, 0, true);
    const cuuint64_t shape[] = {index_heads, batch}, strides[] = {index_heads*sizeof(float)};
    const cuuint32_t tile[] = {index_heads, 1}, steps[] = {1, 1};
    check_driver(cuTensorMapEncodeTiled(&weights, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
        const_cast<float*>(io.weights), shape, strides, tile, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "weight TMA");
    check_cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    shared_bytes), "set paged Indexer shared memory");
}

void PagedIndexer::launch(const Pipeline& io, cudaStream_t stream) const {
    kernel<<<sms, 640, shared_bytes, stream>>>(io.shape.batch, stride, pages,
        reinterpret_cast<const uint32_t*>(io.ends), padded_logits ? padded_logits : io.logits,
        table, nullptr, schedule, q, kv, scales, weights);
    check_cuda(cudaGetLastError(), "launch DeepGEMM Indexer");
    if (padded_logits)
        compact<<<io.shape.batch, 256, 0, stream>>>(padded_logits, io.logits, io.shape.keys, stride);
}
}
