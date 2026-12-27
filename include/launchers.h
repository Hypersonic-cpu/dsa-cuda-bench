#pragma once

#include "dsa_types.h"

namespace dsa {

struct alignas(128) IndexMaps {
    CUtensorMap k, q;
};

struct alignas(128) TensorMaps {
    std::vector<IndexMaps> index;
    CUtensorMap mla_output, mla_q;
};

TensorMaps prepare_index_maps(const Pipeline& io);
TensorMaps prepare_launch(const Pipeline& io, bool consumer_only, bool per_request);
void launch_indexer(const Pipeline& io, const TensorMaps& maps, size_t b, cudaStream_t stream);
void launch_clean_logits(const Pipeline& io, cudaStream_t stream);
void launch_topk(const Pipeline& io, cudaStream_t stream);
void launch_sparse_mla(const Pipeline& io, const TensorMaps& maps, cudaStream_t stream);

}  // namespace dsa
