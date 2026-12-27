#pragma once
#include "dsa_types.h"

namespace dsa {
constexpr int page_tokens = 64;
constexpr int page_bytes = page_tokens * (index_dim + sizeof(float));
constexpr int split_tokens = 256;

struct PagedIndexer {
    CUtensorMap q, kv, scales, weights;
    unsigned sms, pages, stride;
    uint32_t *table, *schedule;
    float* padded_logits;

    void prepare(const Pipeline& io, const HostInputs& host, uint8_t* cache, uint32_t seed);
    void launch(const Pipeline& io, cudaStream_t stream) const;
};
}
