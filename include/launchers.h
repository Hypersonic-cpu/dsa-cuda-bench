#pragma once

#include "dsa_types.h"

namespace dsa {

struct alignas(128) TensorMaps {
    CUtensorMap index_k, index_q, mla_output, mla_q;
};

TensorMaps prepare_launch(const Pipeline& io, bool consumer_only);
void launch_indexer(const Pipeline& io, const TensorMaps& maps, cudaStream_t stream);
void launch_clean_logits(const Pipeline& io, cudaStream_t stream);
void launch_topk(const Pipeline& io, cudaStream_t stream);
void launch_sparse_mla(const Pipeline& io, const TensorMaps& maps, cudaStream_t stream);

}  // namespace dsa
