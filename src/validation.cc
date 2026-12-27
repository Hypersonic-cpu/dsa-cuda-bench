#include "dsa_types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>

namespace dsa {
namespace {

float bf16(uint16_t value) {
    return std::bit_cast<float>(uint32_t(value) << 16);
}

float e4m3(uint8_t value) {
    const int exp = (value >> 3) & 15;
    const int mantissa = value & 7;
    if (exp == 15 && mantissa == 7)
        return std::numeric_limits<float>::quiet_NaN();
    const float magnitude = exp == 0 ? std::ldexp(float(mantissa), -9)
                                     : std::ldexp(float(mantissa + 8), exp - 10);
    return value & 0x80 ? -magnitude : magnitude;
}

void close(double value, double expected, double absolute, double relative, const char* name) {
    if (!std::isfinite(expected) || !std::isfinite(value) ||
        std::abs(value - expected) > absolute + relative * std::abs(expected))
        throw std::runtime_error(std::string(name) + " validation failed: " +
                                 std::to_string(value) + " vs " + std::to_string(expected));
}

void check_logit(const HostInputs& host, const float* row, int q, int key, size_t base) {
    double sum = 0;
    for (int head = 0; head < index_heads; ++head) {
        const auto* q_vec = host.index_q.data() + (q * index_heads + head) * index_dim;
        const auto* k_vec = host.index_k.data() + (base + key) * index_dim;
        double dot = 0;
        for (int d = 0; d < index_dim; ++d)
            dot += double(e4m3(q_vec[d])) * e4m3(k_vec[d]);
        sum += std::max(0.0, dot) * host.weights[q * index_heads + head] * host.key_scale[base + key];
    }
    close(row[key], sum, 1e-5, 2e-4, "Indexer logit");
}

void check_attention(const HostInputs& host, const int32_t* row, const uint16_t* out,
                     const float* lse, int q, int head, size_t base) {
    const size_t q_head = size_t(q) * heads + head;
    const auto* q_vec = host.mla_q.data() + q_head * qk_dim;
    std::array<double, topk> scores;
    for (int k = 0; k < topk; ++k) {
        const auto* kv = host.mla_kv.data() + (base + row[k]) * qk_dim;
        double dot = 0;
        for (int d = 0; d < qk_dim; ++d)
            dot += double(bf16(q_vec[d])) * bf16(kv[d]);
        scores[k] = dot / 24.0;
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    std::array<double, latent_dim> expected{};
    double norm = 0;
    for (int k = 0; k < topk; ++k) {
        const double weight = std::exp(scores[k] - maximum);
        norm += weight;
        const auto* kv = host.mla_kv.data() + (base + row[k]) * qk_dim;
        for (int d = 0; d < latent_dim; ++d)
            expected[d] += weight * bf16(kv[d]);
    }
    close(lse[q_head], (maximum + std::log(norm)) / std::log(2.0), 0.002, 0.0005, "MLA LSE (log2)");
    for (int d = 0; d < latent_dim; ++d)
        close(bf16(out[q_head * latent_dim + d]), expected[d] / norm, 0.002, 0.015, "MLA output");
}

}  // namespace

void check_topk_buckets(const Shape& shape, const HostInputs& host,
                        const std::vector<float>& logits) {
    std::vector<int> sizes(shape.rows());
    std::map<int, int> distribution;
    for (int q = 0; q < shape.rows(); ++q) {
        std::array<int, 256> histogram{};
        const auto* row = logits.data() + size_t(q) * shape.keys;
        for (int key = host.starts[q]; key < host.ends[q]; ++key) {
            const float score = row[key];
            if (!std::isfinite(score))
                throw std::runtime_error("Non-finite Indexer logit at query " +
                                         std::to_string(q) + ", key " + std::to_string(key));
            // Match convert_to_uint16 in the upstream Radix Top-K. Use the
            // FP32 comparison for the sign rule, including for FP16 underflow.
            const uint16_t bits = __half_as_ushort(__float2half_rn(score));
            const uint16_t ordered = score < 0 ? uint16_t(~bits) : uint16_t(bits | 0x8000);
            ++histogram[ordered >> 8];
        }
        int remaining = topk;
        for (auto bin = histogram.rbegin(); bin != histogram.rend(); ++bin) {
            if (*bin >= remaining) {
                sizes[q] = *bin;
                break;
            }
            remaining -= *bin;
        }
        ++distribution[sizes[q]];
    }

    const auto largest = std::max_element(sizes.begin(), sizes.end());
    std::cout << "topk_threshold_bucket_max=" << *largest
              << " capacity=" << bucket_capacity << " per_query=[";
    for (int q = 0; q < shape.rows(); ++q)
        std::cout << (q ? "," : "") << sizes[q];
    std::cout << "] histogram={";
    for (const auto& [size, count] : distribution)
        std::cout << (size == distribution.begin()->first ? "" : ",") << size << ':' << count;
    std::cout << '}' << std::endl;

    if (*largest > bucket_capacity)
        throw std::runtime_error("Radix Top-K threshold bucket overflow at query " +
                                 std::to_string(largest - sizes.begin()) + ": " +
                                 std::to_string(*largest) + " candidates exceed capacity " +
                                 std::to_string(bucket_capacity));
}

void validate(const Shape& shape, const HostInputs& host,
              const std::vector<float>& logits, const std::vector<int32_t>& indices,
              const std::vector<uint16_t>& output, const std::vector<float>& lse) {
    const bool full = !logits.empty();
    std::vector<bool> selected(shape.keys);
    for (int q = 0; q < shape.rows(); ++q) {
        const auto* row_indices = indices.data() + size_t(q) * topk;
        const int end = host.ends[q];
        std::fill(selected.begin(), selected.end(), false);
        for (int k = 0; k < topk; ++k) {
            const int key = row_indices[k];
            if (key < host.starts[q] || key >= end || selected[key])
                throw std::runtime_error("Invalid or duplicate Top-K index at query " + std::to_string(q));
            selected[key] = true;
        }
        if (!full)
            continue;

        const auto* row = logits.data() + size_t(q) * shape.keys;
        float minimum_selected = std::numeric_limits<float>::infinity();
        float maximum_omitted = -std::numeric_limits<float>::infinity();
        for (int key = 0; key < end; ++key) {
            if (!std::isfinite(row[key]))
                throw std::runtime_error("Non-finite logit in valid range");
            if (selected[key])
                minimum_selected = std::min(minimum_selected, row[key]);
            else
                maximum_omitted = std::max(maximum_omitted, row[key]);
        }
        if (maximum_omitted > minimum_selected)
            throw std::runtime_error("Top-K omitted a higher-scoring key");
        for (int key = end; key < shape.keys; ++key)
            if (row[key] != -std::numeric_limits<float>::infinity())
                throw std::runtime_error("Clean Logits left an invalid key unmasked");

        if (q % shape.queries == 0 || q % shape.queries == shape.queries - 1)
            for (int key : {0, end / 2, end - 1})
                check_logit(host, row, q, key, size_t(q / shape.queries) * shape.keys);
    }

    for (float value : lse)
        if (!std::isfinite(value))
            throw std::runtime_error("Non-finite LSE");
    for (uint16_t value : output)
        if (!std::isfinite(bf16(value)))
            throw std::runtime_error("Non-finite MLA output");
    for (int b = 0; b < shape.batch; ++b) {
        for (int s = 0; s < shape.queries; s += std::max(1, shape.queries - 1)) {
            const int q = b * shape.queries + s;
            for (int head : {0, heads / 2, heads - 1})
                check_attention(host, indices.data() + size_t(q) * topk, output.data(),
                                lse.data(), q, head, size_t(b) * shape.keys);
        }
    }
    std::cout << "Validation passed\n";
}

}  // namespace dsa
