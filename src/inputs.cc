#include "dsa_types.h"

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
    uint32_t bits() { return engine_(); }
    float uniform() { return static_cast<float>(bits() >> 8) * 0x1p-24f; }

private:
    std::mt19937 engine_;
};

uint16_t bf16(float value) {
    auto bits = std::bit_cast<uint32_t>(value);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

void set_ranges(HostInputs& input, const Shape& shape) {
    input.starts.assign(shape.queries, 0);
    input.ends.resize(shape.queries);
    input.q_start = {shape.first_query};
    for (int q = 0; q < shape.queries; ++q)
        input.ends[q] = shape.first_query + q + 1;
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
    input.index_q.resize(size_t(shape.queries) * index_heads * index_dim);
    input.index_k.resize(size_t(shape.keys) * index_dim);
    input.weights.resize(size_t(shape.queries) * index_heads);
    input.key_scale.resize(shape.keys);
    input.mla_q.resize(size_t(shape.queries) * heads * qk_dim);
    input.mla_kv.resize(size_t(shape.keys) * qk_dim);
    set_ranges(input, shape);

    // E4M3 values in [1, 2]. Positive head weights sum to one, so the
    // unscaled score is in [128, 512] for every query and key.
    for (auto* values : {&input.index_q, &input.index_k})
        for (auto& value : *values)
            value = 0x38u + random.bits() % 9;
    for (auto& weight : input.weights)
        weight = 1.0f / index_heads;

    // Adjacent scale groups have disjoint first-pass radix bins. Each group
    // contains at most ceil(L/8) tokens, bounding the upstream bucket size.
    for (int key = 0; key < shape.keys; ++key)
        input.key_scale[key] = std::ldexp(1.0f + 0.25f * random.uniform(), (key % 8) * 3 - 15);
    for (size_t i = input.key_scale.size(); i > 1; --i)
        std::swap(input.key_scale[i - 1], input.key_scale[random.bits() % i]);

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
    input.index_q = read_blob<uint8_t>(directory, "index_q.bin", size_t(queries) * index_heads * index_dim);
    input.index_k = read_blob<uint8_t>(directory, "index_k.bin", size_t(keys) * index_dim);
    input.key_scale = read_blob<float>(directory, "index_k_scale.bin", keys);
    input.weights = read_blob<float>(directory, "weights.bin", size_t(queries) * index_heads);
    input.mla_q = read_blob<uint16_t>(directory, "mla_q.bin", size_t(queries) * heads * qk_dim);
    input.mla_kv = read_blob<uint16_t>(directory, "mla_kv.bin", size_t(keys) * qk_dim);
    set_ranges(input, shape);
    return input;
}

}  // namespace dsa
