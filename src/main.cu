#include "paged_indexer.h"
#include "smxx/get_mla_metadata.h"
#include "smxx/mla_combine.h"
#include "sm90/decode/sparse_fp8/splitkv_mla.h"
#include "launchers.h"

#include <algorithm>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace dsa;

struct Options {
    Shape shape;
    int indexer_streams = 0;
    int warmup = 5;
    int iterations = 10;
    uint32_t seed = 0;
    bool tilelang_indexer = false;
    bool flash = false;
    bool validate = false;
    bool consumer_only = false;
    bool help = false;
    std::string capture;
};

void usage() {
    std::cout << "Usage: dsa_bench [--batch 1] [--q-len 128] [--kv-len 8192] [--topk 2048]\n"
                 "                 [--q-start P] [--warmup 5] [--iters 10] [--seed 0]\n"
                 "                 [--tilelang-indexer] [--indexer-streams 0] [--mode full|consumer-only] [--flashmla] [--validate]\n"
                 "                 [--input synthetic|capture] [--input-file MANIFEST]\n";
}

template <class T>
T number(std::string_view value, std::string_view option) {
    T result{};
    const auto converted = std::from_chars(value.data(), value.data() + value.size(), result);
    if (converted.ec != std::errc{} || converted.ptr != value.data() + value.size())
        throw std::invalid_argument("Invalid number for " + std::string(option));
    return result;
}

Options parse(int argc, char** argv) {
    Options options;
    std::string_view input;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--help" || key == "-h") {
            options.help = true;
            return options;
        }
        if (key == "--tilelang-indexer") { options.tilelang_indexer = true; continue; }
        if (key == "--flashmla") { options.flash = true; continue; }
        if (key == "--validate") {
            options.validate = true;
            continue;
        }
        if (++i == argc)
            throw std::invalid_argument("Missing value for " + std::string(key));
        const std::string_view value = argv[i];
        if (key == "--q-len")
            options.shape.queries = number<int>(value, key);
        else if (key == "--kv-len")
            options.shape.keys = number<int>(value, key);
        else if (key == "--q-start") {
            options.shape.first_query = number<int>(value, key);
            if (options.shape.first_query < 0)
                throw std::invalid_argument("--q-start must be non-negative");
        } else if (key == "--warmup")
            options.warmup = number<int>(value, key);
        else if (key == "--iters")
            options.iterations = number<int>(value, key);
        else if (key == "--seed")
            options.seed = number<uint32_t>(value, key);
        else if (key == "--indexer-streams")
            options.indexer_streams = number<int>(value, key);
        else if (key == "--batch")
            options.shape.batch = number<int>(value, key);
        else if (key == "--topk") {
            if (number<int>(value, key) != topk)
                throw std::invalid_argument("The compiled profile requires topk=2048");
        } else if (key == "--mode") {
            if (value != "full" && value != "consumer-only")
                throw std::invalid_argument("Expected --mode full or consumer-only");
            options.consumer_only = value == "consumer-only";
        } else if (key == "--input") {
            if (value != "synthetic" && value != "capture")
                throw std::invalid_argument("Expected --input synthetic or capture");
            input = value;
        } else if (key == "--input-file") {
            if (value.empty())
                throw std::invalid_argument("--input-file requires a manifest path");
            options.capture = value;
        } else
            throw std::invalid_argument("Unknown option " + std::string(key));
    }

    auto& [queries, keys, first, batch] = options.shape;
    if (batch < 1 || queries < 1 || queries > keys || keys < topk)
        throw std::invalid_argument("Require batch >= 1, 1 <= q-len <= kv-len and kv-len >= 2048");
    if (first == -1)
        first = keys - queries;
    if (first < topk - 1 || first > keys - queries)
        throw std::invalid_argument("Require q-start + 1 >= topk and q-start + q-len <= kv-len");
    if (options.indexer_streams < 0)
        throw std::invalid_argument("Require indexer-streams >= 0");
    if (options.warmup < 0 || options.iterations < 1)
        throw std::invalid_argument("Require warmup >= 0 and iters >= 1");
    if ((input == "synthetic" && !options.capture.empty()) ||
        (input == "capture" && options.capture.empty()))
        throw std::invalid_argument("--input-file is required for capture input");
    return options;
}

template <class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        if (count_ != 0)
            check_cuda(cudaMalloc(&pointer_, count_ * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { if (pointer_) cudaFree(pointer_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data() const { return pointer_; }

    void upload(const std::vector<T>& source) const {
        if (source.size() != count_)
            throw std::logic_error("Device buffer upload size mismatch");
        check_cuda(cudaMemcpy(pointer_, source.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "upload input");
    }

    std::vector<T> download() const {
        std::vector<T> result(count_);
        if (count_ != 0)
            check_cuda(cudaMemcpy(result.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download result");
        return result;
    }
private:
    size_t count_;
    T* pointer_ = nullptr;
};

struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { check_cuda(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Event {
    cudaEvent_t handle = nullptr;
    Event() { check_cuda(cudaEventCreate(&handle), "create timing event"); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

__global__ void global_indices(const int* local, int* global, int keys) {
    int i = blockIdx.x * topk + threadIdx.x;
    for (int k = 0; k < topk; k += blockDim.x)
        global[i+k] = local[i+k] + blockIdx.x * keys;
}

void run(const Options& options) {
    const Shape& shape = options.shape;
    const bool flash = options.flash;
    if (flash && shape.queries != 1)
        throw std::invalid_argument("--flashmla requires --q-len 1");
    auto host = options.capture.empty() ? make_synthetic(shape, options.seed)
                                               : read_capture(shape, options.capture);
    int device;
    check_cuda(cudaGetDevice(&device), "get CUDA device");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "get CUDA device properties");
    if (properties.major != 9 || properties.minor != 0)
        throw std::runtime_error("dsa_bench contains Hopper sm_90a kernels and requires an SM90 device");

    const bool full = !options.consumer_only;
    const bool paged = full && shape.queries == 1 && !options.tilelang_indexer && !options.indexer_streams;
    // Pack independent requests into one official Indexer grid. Each CTA
    // handles two Q rows, so never let a pair straddle request boundaries.
    const int padded = shape.queries + shape.queries % 2;
    const size_t row_bytes = size_t(shape.keys) * sizeof(float);
    int group = 1;
    if (full && !paged && !options.indexer_streams) {
        // Bound the dense score workspace by 512 MiB, including padding.
        while (group < shape.batch && size_t(group + 1) * (group + 1) <=
               (size_t{512} << 20) / row_bytes / padded)
            ++group;
    }
    const size_t packed_rows = group > 1 ? size_t(shape.batch) * padded : 0;
    DeviceBuffer<uint8_t> index_q(full && group == 1 ? host.index_q.size() : 0), index_k(full && !paged ? host.index_k.size() : 0);
    DeviceBuffer<float> scales(full && !paged ? host.key_scale.size() : 0), weights(full && group == 1 ? host.weights.size() : 0);
    DeviceBuffer<int32_t> starts(full ? host.starts.size() : 0), ends(full ? host.ends.size() : 0), q_start(1);
    DeviceBuffer<uint16_t> mla_q(host.mla_q.size()), mla_kv(flash ? 0 : host.mla_kv.size());
    DeviceBuffer<uint8_t> packed_kv(flash ? shape.tokens()*656 : 0);
    DeviceBuffer<float> logits(full ? size_t(shape.rows()) * shape.keys : 0), lse(size_t(shape.rows()) * heads);
    DeviceBuffer<int32_t> indices(size_t(shape.rows()) * topk);
    DeviceBuffer<uint16_t> output(size_t(shape.rows()) * heads * latent_dim);
    if (full) {
        if (group == 1) {
            index_q.upload(host.index_q);
            weights.upload(host.weights);
        }
        if (!paged) {
            index_k.upload(host.index_k);
            scales.upload(host.key_scale);
        }
        starts.upload(host.starts);
        ends.upload(host.ends);
    } else {
        std::vector<int32_t> fixture(size_t(shape.rows()) * topk);
        std::mt19937 random(options.seed);
        for (int q = 0; q < shape.rows(); ++q) {
            std::vector<int32_t> keys(host.ends[q]);
            for (int key = 0; key < host.ends[q]; ++key)
                keys[key] = key;
            for (int k = 0; k < topk; ++k) {
                const int slot = k + random() % (host.ends[q] - k);
                std::swap(keys[k], keys[slot]);
                fixture[size_t(q) * topk + k] = keys[k];
            }
        }
        indices.upload(fixture);
    }
    q_start.upload(host.q_start);
    mla_q.upload(host.mla_q);
    if (flash) packed_kv.upload(pack_flash_kv(host));
    else mla_kv.upload(host.mla_kv);
    const Pipeline io{shape, index_q.data(), index_k.data(), scales.data(), weights.data(),
                      starts.data(), ends.data(), q_start.data(), mla_q.data(), mla_kv.data(),
                      logits.data(), indices.data(), output.data(), lse.data()};
    Stream stream;
    PagedIndexer dg{};
    dg.sms = properties.multiProcessorCount;
    dg.pages = (shape.keys + page_tokens - 1) / page_tokens;
    dg.stride = (shape.keys + split_tokens - 1) / split_tokens * split_tokens;
    const size_t blocks = paged ? size_t(shape.batch) * dg.pages : 0;
    DeviceBuffer<uint8_t> pages(blocks * page_bytes);
    DeviceBuffer<uint32_t> table(blocks), schedule(paged ? 2*(dg.sms + 1) : 0);
    DeviceBuffer<float> aligned_logits(paged && dg.stride != shape.keys ? size_t(shape.batch)*dg.stride : 0);
    if (paged) {
        dg.table = table.data();
        dg.schedule = schedule.data();
        dg.padded_logits = aligned_logits.data();
        dg.prepare(io, host, pages.data(), options.seed);
    }
    const int parts = flash ? std::max(properties.multiProcessorCount / 2, 1) : 0;
    const int splits = flash ? shape.batch + parts : 0;
    DeviceBuffer<int> metadata(parts * TileSchedulerMetaDataSize), offsets(flash ? shape.batch+1 : 0);
    DeviceBuffer<int> physical(flash ? size_t(shape.batch)*topk : 0);
    DeviceBuffer<float> partial_lse(splits * heads), partial_o(size_t(splits)*heads*latent_dim);
    DecodingParams p{};
    if (flash) {
        p.b = shape.batch;
        p.s_q = p.h_k = 1;
        p.q_seq_per_hk = p.h_q = p.q_head_per_hk = heads;
        p.d = qk_dim;
        p.d_v = latent_dim;
        p.scale_softmax = 1.f / 24;
        p.scale_softmax_log2 = p.scale_softmax * M_LOG2E;
        p.topk = topk;
        p.q_ptr = mla_q.data();
        p.k_ptr = packed_kv.data();
        p.o_ptr = output.data();
        p.softmax_lse_ptr = lse.data();
        p.indices_ptr = physical.data();
        p.q_row_stride = p.q_head_stride = qk_dim;
        p.o_row_stride = p.o_head_stride = latent_dim;
        p.q_batch_stride = heads*qk_dim;
        p.o_batch_stride = heads*latent_dim;
        p.page_block_size = 64;
        p.num_blocks = (shape.tokens()+63)/64;
        p.k_batch_stride = 64*656;
        p.k_row_stride = p.k_head_stride = 656;
        p.indices_batch_stride = p.indices_row_stride = topk;
        p.tile_scheduler_metadata_ptr = metadata.data();
        p.num_sm_parts = parts;
        p.num_splits_ptr = offsets.data();
        p.total_num_splits = splits;
        p.softmax_lseaccum_ptr = partial_lse.data();
        p.oaccum_ptr = partial_o.data();
        GetDecodingMetadataParams meta{nullptr, metadata.data(), offsets.data(), p.b, 64, 5, parts, topk};
        run_get_mla_metadata_kernel(meta, stream.handle);
    }
    const auto maps = prepare_launch(io, options.consumer_only, !paged && group == 1);
    DeviceBuffer<uint8_t> packed_q(packed_rows * index_heads * index_dim);
    DeviceBuffer<float> packed_weights(packed_rows * index_heads);
    DeviceBuffer<int32_t> packed_starts(packed_rows), packed_ends(packed_rows);
    DeviceBuffer<float> scratch(group > 1 ? size_t(group) * group * padded * shape.keys : 0);
    std::vector<Pipeline> groups;
    std::vector<TensorMaps> group_maps;
    if (group > 1) {
        std::vector<uint8_t> q(packed_rows * index_heads * index_dim);
        std::vector<float> w(packed_rows * index_heads);
        std::vector<int32_t> lo(packed_rows), hi(packed_rows);
        for (int b = 0; b < shape.batch; ++b) {
            const size_t src = size_t(b) * shape.queries;
            const size_t dst = size_t(b) * padded;
            std::copy_n(host.index_q.data() + src * index_heads * index_dim,
                        size_t(shape.queries) * index_heads * index_dim,
                        q.data() + dst * index_heads * index_dim);
            std::copy_n(host.weights.data() + src * index_heads, size_t(shape.queries) * index_heads,
                        w.data() + dst * index_heads);
            for (int j = 0; j < padded; ++j) {
                lo[dst + j] = (b % group) * shape.keys;
                hi[dst + j] = lo[dst + j] + (j < shape.queries ? host.ends[src + j] : 0);
            }
        }
        packed_q.upload(q);
        packed_weights.upload(w);
        packed_starts.upload(lo);
        packed_ends.upload(hi);
        for (int b = 0; b < shape.batch; b += group) {
            const int count = std::min(group, shape.batch - b);
            const size_t row = size_t(b) * padded;
            const size_t key = size_t(b) * shape.keys;
            auto part = io;
            part.shape = Shape{count * padded, count * shape.keys, 0, 1};
            part.index_q = packed_q.data() + row * index_heads * index_dim;
            part.index_k += key * index_dim;
            part.key_scale += key;
            part.weights = packed_weights.data() + row * index_heads;
            part.starts = packed_starts.data() + row;
            part.ends = packed_ends.data() + row;
            part.logits = scratch.data();
            groups.push_back(part);
            group_maps.push_back(prepare_index_maps(part));
        }
    }
    const int lanes = full && options.indexer_streams ? std::min(options.indexer_streams, shape.batch) : 1;
    std::vector<Stream> workers(lanes - 1);
    std::vector<Event> done(lanes - 1);
    Event ready;
    auto index_batch = [&] {
        if (paged) return dg.launch(io, stream.handle);
        if (group > 1) {
            for (size_t i = 0; i < groups.size(); ++i) {
                const auto& part = groups[i];
                launch_indexer(part, group_maps[i], 0, stream.handle);
                // Extract only the diagonal blocks. Top-K keeps local indices.
                for (int r = 0; r < part.shape.queries; ++r) {
                    const int j = r % padded;
                    if (j == shape.queries) continue;
                    const size_t dst = (i * group + r / padded) * shape.queries + j;
                    const size_t src = size_t(r) * part.shape.keys + size_t(r / padded) * shape.keys;
                    check_cuda(cudaMemcpyAsync(io.logits + dst * shape.keys, part.logits + src,
                                               host.ends[dst] * sizeof(float), cudaMemcpyDeviceToDevice,
                                               stream.handle), "compact Indexer logits");
                }
            }
            return;
        }
        // Fork after the previous iteration and join before Clean Logits.
        if (lanes > 1) {
            check_cuda(cudaEventRecord(ready.handle, stream.handle), "record Indexer start");
            for (auto& worker : workers)
                check_cuda(cudaStreamWaitEvent(worker.handle, ready.handle, 0), "wait for Indexer start");
        }
        for (int b = 0; b < shape.batch; ++b) {
            const int lane = b % lanes;
            launch_indexer(io, maps, b, lane ? workers[lane - 1].handle : stream.handle);
        }
        for (size_t i = 0; i < workers.size(); ++i) {
            check_cuda(cudaEventRecord(done[i].handle, workers[i].handle), "record Indexer completion");
            check_cuda(cudaStreamWaitEvent(stream.handle, done[i].handle, 0), "join Indexer streams");
        }
    };
    // Read the actual GPU scores once before any Top-K launch. The Indexer
    // and its immutable inputs are the same for preflight and every iteration.
    if (full) {
        index_batch();
        launch_clean_logits(io, stream.handle);
        check_cuda(cudaStreamSynchronize(stream.handle), "synchronize Top-K preflight");
        std::cout << "topk_preflight input=" << (options.capture.empty() ? "synthetic" : "capture")
                  << " batch=" << shape.batch << " q_len=" << shape.queries << " kv_len=" << shape.keys
                  << " q_start=" << shape.first_query << " seed=" << options.seed << '\n';
        check_topk_buckets(shape, host, logits.download());
    }
    auto iteration = [&] {
        if (full) {
            index_batch();
            launch_clean_logits(io, stream.handle);
            launch_topk(io, stream.handle);
        }
        if (flash) {
            global_indices<<<shape.batch, 256, 0, stream.handle>>>(indices.data(), physical.data(), shape.keys);
            sm90::run_flash_splitkv_mla_fp8_sparse_kernel(p, stream.handle);
            run_flash_mla_combine_kernel<cutlass::bfloat16_t>(p, stream.handle);
        } else {
            launch_sparse_mla(io, maps, stream.handle);
        }
    };

    Event begin, end;
    for (int i = 0; i < options.warmup; ++i)
        iteration();
    check_cuda(cudaEventRecord(begin.handle, stream.handle), "record start");
    for (int i = 0; i < options.iterations; ++i)
        iteration();
    check_cuda(cudaEventRecord(end.handle, stream.handle), "record end");
    check_cuda(cudaEventSynchronize(end.handle), "synchronize pipeline");
    float elapsed = 0;
    check_cuda(cudaEventElapsedTime(&elapsed, begin.handle, end.handle), "measure pipeline");
    std::cout << "mode=" << (full ? "full" : "consumer-only")
              << " input=" << (options.capture.empty() ? "synthetic" : "capture")
              << " batch=" << shape.batch << " q_len=" << shape.queries << " kv_len=" << shape.keys
              << " indexer=" << (paged ? "deepgemm" : full ? "tilelang" : "none")
              << " indexer_group=" << (paged ? shape.batch : group)
              << " indexer_streams=" << (full ? lanes : 0)
              << " q_start=" << shape.first_query << " topk=" << topk
              << " logits_bytes=" << (full ? size_t(shape.rows()) * shape.keys * sizeof(float) : 0)
              << " warmup=" << options.warmup << " iters=" << options.iterations
              << " avg_ms=" << std::fixed << std::setprecision(4) << elapsed / options.iterations << '\n';
    if (options.validate) {
        auto values = lse.download();
        if (flash) for (float& x : values) x *= M_LOG2E;
        dsa::validate(shape, host, logits.download(), indices.download(), output.download(), values);
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        if (options.help)
            usage();
        else
            run(options);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "dsa_bench: " << error.what() << '\n';
        return 1;
    }
}
