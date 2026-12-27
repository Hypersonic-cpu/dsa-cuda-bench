#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace dsa {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

inline void check_driver(CUresult status, const char* operation) {
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA driver error"));
    }
}

inline constexpr int index_heads = 64;
inline constexpr int index_dim = 128;
inline constexpr int heads = 128;
inline constexpr int latent_dim = 512;
inline constexpr int rope_dim = 64;
inline constexpr int qk_dim = latent_dim + rope_dim;
inline constexpr int topk = 2048;
inline constexpr int bucket_capacity = 4096;

struct Shape {
    int queries = 128;
    int keys = 8192;
    int first_query = -1;
    int batch = 1;

    int rows() const { return batch * queries; }
    size_t tokens() const { return size_t(batch) * keys; }
};

struct HostInputs {
    std::vector<uint8_t> index_q, index_k;
    std::vector<float> key_scale, weights;
    std::vector<int32_t> starts, ends, q_start;
    std::vector<uint16_t> mla_q, mla_kv;
};

struct Pipeline {
    Shape shape;
    const uint8_t* index_q;
    const uint8_t* index_k;
    const float* key_scale;
    const float* weights;
    const int32_t* starts;
    const int32_t* ends;
    const int32_t* q_start;
    const uint16_t* mla_q;
    const uint16_t* mla_kv;
    float* logits;
    int32_t* indices;
    uint16_t* output;
    float* lse;
};

std::vector<uint8_t> pack_flash_kv(HostInputs& host);
HostInputs make_synthetic(const Shape& shape, uint32_t seed);
HostInputs read_capture(const Shape& shape, const std::string& manifest_file);
void check_topk_buckets(const Shape& shape, const HostInputs& host,
                        const std::vector<float>& logits);
void validate(const Shape& shape, const HostInputs& host,
              const std::vector<float>& logits, const std::vector<int32_t>& indices,
              const std::vector<uint16_t>& output, const std::vector<float>& lse);

}  // namespace dsa
