#include "dsa_types.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>

namespace dsa {
namespace {

class Random {
public:
    explicit Random(uint32_t seed) : engine_(seed) {}
    float uniform() { return static_cast<float>(engine_() >> 8) * 0x1p-24f; }
    float normal() { return normal_(engine_); }

private:
    std::mt19937 engine_;
    std::normal_distribution<float> normal_;
};

uint16_t bf16(float value) {
    auto bits = std::bit_cast<uint32_t>(value);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float round_to_bf16(float value) {
    return std::bit_cast<float>(uint32_t(bf16(value)) << 16);
}

uint8_t e4m3(float value) {
    return __nv_cvt_float_to_fp8(value, __NV_NOSAT, __NV_E4M3);
}

void set_ranges(HostInputs& input, const Shape& shape) {
    input.starts.assign(shape.rows(), 0);
    input.ends.resize(shape.rows());
    input.q_start = {shape.first_query};
    for (int q = 0; q < shape.rows(); ++q)
        input.ends[q] = shape.first_query + q % shape.queries + 1;
}

template <class T>
std::vector<T> read_blob(const std::filesystem::path& dir, const char* name, size_t count) {
    const auto path = dir / name;
    std::ifstream file(path, std::ios::binary);
    std::vector<T> data(count);
    if (!file.read(reinterpret_cast<char*>(data.data()), count * sizeof(T)) ||
        file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Incorrect size or unreadable tensor " + path.string());
    return data;
}

}  // namespace

HostInputs make_synthetic(const Shape& shape, uint32_t seed) {
    HostInputs input;
    Random random(seed);
    input.index_q.resize(size_t(shape.rows()) * index_heads * index_dim);
    input.index_k.resize(shape.tokens() * index_dim);
    input.weights.resize(size_t(shape.rows()) * index_heads);
    input.key_scale.resize(shape.tokens());
    input.mla_q.resize(size_t(shape.rows()) * heads * qk_dim);
    input.mla_kv.resize(shape.tokens() * qk_dim);
    set_ranges(input, shape);

    // TileLang's indexer casts BF16 Q directly and scales BF16 K per token.
    for (auto& value : input.index_q)
        value = e4m3(round_to_bf16(random.normal()));
    for (size_t key = 0; key < shape.tokens(); ++key) {
        std::array<float, index_dim> row;
        float amax = 1e-4f;
        for (auto& value : row) {
            value = round_to_bf16(random.normal());
            amax = std::max(amax, std::abs(value));
        }
        const float scale = amax / 448.0f;
        input.key_scale[key] = scale;
        const float inverse_scale = 1.0f / scale;
        for (int d = 0; d < index_dim; ++d)
            input.index_k[size_t(key) * index_dim + d] = e4m3(row[d] * inverse_scale);
    }
    for (auto& weight : input.weights)
        weight = random.normal();

    for (auto* values : {&input.mla_q, &input.mla_kv})
        for (auto& value : *values)
            value = bf16(2.0f * random.uniform() - 1.0f);
    return input;
}

HostInputs read_capture(const Shape& shape, const std::string& manifest_file) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream manifest(manifest_file);
    std::string version;
    int queries = 0, keys = 0, first = 0;
    float attention_scale = 0;
    if (!(manifest >> version >> queries >> keys >> first >> attention_scale) ||
        version != "dsa-capture-le-v1" || queries != shape.queries ||
        keys != shape.keys || first != shape.first_query)
        throw std::runtime_error("Capture manifest version or shape differs from the CLI");
    if (!std::isfinite(attention_scale) || std::abs(attention_scale - 1.0f / 24) > 1e-7f)
        throw std::runtime_error("Capture attention scale must match the compiled profile (1/24)");

    HostInputs input;
    const auto directory = std::filesystem::path(manifest_file).parent_path();
    input.index_q = read_blob<uint8_t>(directory, "index_q.bin", size_t(shape.rows()) * index_heads * index_dim);
    input.index_k = read_blob<uint8_t>(directory, "index_k.bin", shape.tokens() * index_dim);
    input.key_scale = read_blob<float>(directory, "index_k_scale.bin", shape.tokens());
    input.weights = read_blob<float>(directory, "weights.bin", size_t(shape.rows()) * index_heads);
    input.mla_q = read_blob<uint16_t>(directory, "mla_q.bin", size_t(shape.rows()) * heads * qk_dim);
    input.mla_kv = read_blob<uint16_t>(directory, "mla_kv.bin", shape.tokens() * qk_dim);
    set_ranges(input, shape);
    return input;
}

}  // namespace dsa
