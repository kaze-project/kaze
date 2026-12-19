#include <kaze/front.hpp>
#include <utility>
#include <vector>

int main() {
    kaze::Server server({
        .model = "crates/kaze-front/examples/echo-model",
        .max_model_len = 4096,
        .name = "echo",
    });
    server.shutdown_on_ctrl_c();

    std::vector<kaze::Request> running;
    while (server.running()) {
        // Bound intake so new arrivals cannot starve decode.
        for (int i = 0; i < 256; ++i) {
            auto req = running.empty() ? server.wait() : server.poll();
            if (!req) break;
            running.push_back(std::move(req));
        }

        for (auto& req : running) {
            if (req.done()) continue;
            auto prompt = req.prompt();
            auto pos = req.generated();
            if (pos < prompt.size()) {
                req.emit(prompt[pos]);
            } else {
                if (auto eos = req.eos()) req.emit(*eos);
                if (!req.done()) req.finish();
            }
        }

        std::erase_if(running, [](const auto& req) { return req.done(); });
        server.report(running.size());
    }
    return server.shutdown();
}
