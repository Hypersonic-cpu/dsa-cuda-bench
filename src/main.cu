#include "launchers.h"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace dsa;

struct Options {
    Shape shape;
    int warmup = 5;
    int iterations = 10;
    uint32_t seed = 0;
    bool validate = false;
    bool consumer_only = false;
    bool help = false;
    std::string capture;
};

void usage() {
    std::cout << "Usage: dsa_bench [--batch 1] [--q-len 128] [--kv-len 8192] [--topk 2048]\n"
                 "                 [--q-start P] [--warmup 5] [--iters 10] [--seed 0]\n"
                 "                 [--mode full|consumer-only] [--validate]\n"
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
        else if (key == "--batch") {
            if (number<int>(value, key) != 1)
                throw std::invalid_argument("The compiled profile requires batch=1");
        } else if (key == "--topk") {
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

    auto& [queries, keys, first] = options.shape;
    if (queries < 2 || queries % 2 || queries > keys || keys < topk || keys > 32768)
        throw std::invalid_argument("Require even q-len >= 2, q-len <= kv-len and 2048 <= kv-len <= 32768");
    if (first == -1)
        first = keys - queries;
    if (first < topk - 1 || first > keys - queries)
        throw std::invalid_argument("Require q-start + 1 >= topk and q-start + q-len <= kv-len");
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

void run(const Options& options) {
    const Shape& shape = options.shape;
    const auto host = options.capture.empty() ? make_synthetic(shape, options.seed)
                                               : read_capture(shape, options.capture);
    int device;
    check_cuda(cudaGetDevice(&device), "get CUDA device");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "get CUDA device properties");
    if (properties.major != 9 || properties.minor != 0)
        throw std::runtime_error("dsa_bench contains Hopper sm_90a kernels and requires an SM90 device");

    const bool full = !options.consumer_only;
    DeviceBuffer<uint8_t> index_q(full ? host.index_q.size() : 0), index_k(full ? host.index_k.size() : 0);
    DeviceBuffer<float> scales(full ? host.key_scale.size() : 0), weights(full ? host.weights.size() : 0);
    DeviceBuffer<int32_t> starts(full ? host.starts.size() : 0), ends(full ? host.ends.size() : 0), q_start(1);
    DeviceBuffer<uint16_t> mla_q(host.mla_q.size()), mla_kv(host.mla_kv.size());
    DeviceBuffer<float> logits(full ? size_t(shape.queries) * shape.keys : 0), lse(size_t(shape.queries) * heads);
    DeviceBuffer<int32_t> indices(size_t(shape.queries) * topk);
    DeviceBuffer<uint16_t> output(size_t(shape.queries) * heads * latent_dim);
    if (full) {
        index_q.upload(host.index_q);
        index_k.upload(host.index_k);
        scales.upload(host.key_scale);
        weights.upload(host.weights);
        starts.upload(host.starts);
        ends.upload(host.ends);
    } else {
        std::vector<int32_t> fixture(size_t(shape.queries) * topk);
        std::mt19937 random(options.seed);
        for (int q = 0; q < shape.queries; ++q) {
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
    mla_kv.upload(host.mla_kv);
    const Pipeline io{shape, index_q.data(), index_k.data(), scales.data(), weights.data(),
                      starts.data(), ends.data(), q_start.data(), mla_q.data(), mla_kv.data(),
                      logits.data(), indices.data(), output.data(), lse.data()};
    Stream stream;
    const auto maps = prepare_launch(io, options.consumer_only);
    // Read the actual GPU scores once before any Top-K launch. The Indexer
    // and its immutable inputs are the same for preflight and every iteration.
    if (full) {
        launch_indexer(io, maps, stream.handle);
        launch_clean_logits(io, stream.handle);
        check_cuda(cudaStreamSynchronize(stream.handle), "synchronize Top-K preflight");
        std::cout << "topk_preflight input=" << (options.capture.empty() ? "synthetic" : "capture")
                  << " q_len=" << shape.queries << " kv_len=" << shape.keys
                  << " q_start=" << shape.first_query << " seed=" << options.seed << '\n';
        check_topk_buckets(shape, host, logits.download());
    }
    auto iteration = [&] {
        if (full) {
            launch_indexer(io, maps, stream.handle);
            launch_clean_logits(io, stream.handle);
            launch_topk(io, stream.handle);
        }
        launch_sparse_mla(io, maps, stream.handle);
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
              << " batch=1 q_len=" << shape.queries << " kv_len=" << shape.keys
              << " q_start=" << shape.first_query << " topk=" << topk
              << " logits_bytes=" << (full ? size_t(shape.queries) * shape.keys * sizeof(float) : 0)
              << " warmup=" << options.warmup << " iters=" << options.iterations
              << " avg_ms=" << std::fixed << std::setprecision(4) << elapsed / options.iterations << '\n';
    if (options.validate)
        dsa::validate(shape, host, logits.download(), indices.download(), output.download(), lse.download());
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
