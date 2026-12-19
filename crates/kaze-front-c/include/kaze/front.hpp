#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace kaze {

struct ServeOptions {
    std::string model;
    std::uint32_t max_model_len;
    std::string name = {};
    std::uint16_t port = 8000;
    bool sampling = false;
};

struct SamplingParams {
    float temperature;
    std::int32_t top_k;
    float top_p;
    float min_p;
    std::uint64_t seed;
    bool has_seed;
};

namespace detail {
struct Frontend;
struct Sample;
extern "C" {
Frontend* kaze_start(const char*, const char*, std::uint32_t, std::uint16_t, bool);
void kaze_ctrl_c(const Frontend*);
bool kaze_running(const Frontend*);
void kaze_report(const Frontend*, std::uint64_t, std::uint64_t, double);
int kaze_shutdown(Frontend*);
Sample* kaze_next(Frontend*, bool);
void kaze_drop_request(Sample*);
SamplingParams kaze_sampling(const Sample*);
const std::uint32_t* kaze_prompt(const Sample*, std::size_t*);
bool kaze_eos(const Sample*, std::uint32_t*);
bool kaze_done(const Sample*);
std::size_t kaze_generated(const Sample*);
void kaze_emit(Sample*, const std::uint32_t*, std::size_t);
void kaze_finish(Sample*);
void kaze_fail(Sample*, const char*);
}

struct Drop {
    void operator()(Frontend* p) const { kaze_shutdown(p); }
    void operator()(Sample* p) const { kaze_drop_request(p); }
};
} // namespace detail

class Request {
    friend class Server;
    std::unique_ptr<detail::Sample, detail::Drop> sample;
    explicit Request(detail::Sample* p) : sample(p) {}

public:
    explicit operator bool() const { return bool(sample); }
    bool done() const { return kaze_done(sample.get()); }
    std::size_t generated() const { return kaze_generated(sample.get()); }
    SamplingParams sampling() const { return kaze_sampling(sample.get()); }

    std::span<const std::uint32_t> prompt() const {
        std::size_t len;
        auto data = kaze_prompt(sample.get(), &len);
        return {data, len};
    }

    std::optional<std::uint32_t> eos() const {
        std::uint32_t id;
        if (kaze_eos(sample.get(), &id)) return id;
        return std::nullopt;
    }

    void emit(std::uint32_t id) { kaze_emit(sample.get(), &id, 1); }
    void emit(std::span<const std::uint32_t> ids) { kaze_emit(sample.get(), ids.data(), ids.size()); }
    void finish() { kaze_finish(sample.get()); }
    void fail(const std::string& message) { kaze_fail(sample.get(), message.c_str()); }
};

class Server {
    std::unique_ptr<detail::Frontend, detail::Drop> frontend;

public:
    explicit Server(const ServeOptions& opts)
        : frontend(detail::kaze_start(opts.model.c_str(), opts.name.c_str(),
                                     opts.max_model_len, opts.port, opts.sampling)) {
        if (!frontend) throw std::runtime_error("failed to start kaze-front");
    }

    void shutdown_on_ctrl_c() { kaze_ctrl_c(frontend.get()); }
    bool running() const { return frontend && kaze_running(frontend.get()); }
    Request wait() { return Request(kaze_next(frontend.get(), true)); }
    Request poll() { return Request(kaze_next(frontend.get(), false)); }
    void report(std::uint64_t running, std::uint64_t waiting = 0, double kv_usage = 0) {
        kaze_report(frontend.get(), running, waiting, kv_usage);
    }
    [[nodiscard]] int shutdown() { return frontend ? kaze_shutdown(frontend.release()) : 0; }
};

} // namespace kaze
