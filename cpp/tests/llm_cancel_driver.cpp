// Cancels requests and prints one JSON line per step. tests/test_llm_client.py builds and runs it.
// Usage: llm_cancel_driver BASE_URL cancel|poll|throw
#include "mk_llm.hpp"

#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const std::string how = argv[2];
    mk::LLMConfig cfg;
    cfg.base_url = argv[1];
    cfg.audit_path = "";
    cfg.api_key = "DUMMY";
    cfg.timeout_s = 30.0;
    mk::LLMClient client(cfg);
    const nlohmann::json messages = {{{"role", "user"}, {"content", "hello"}}};

    const auto start = Clock::now();
    const auto is_due = [start]() { return seconds_since(start) > 0.5; };
    std::unique_ptr<mk::CancelToken> token;
    if (how == "poll") {
        token = std::make_unique<mk::CancelToken>(is_due);
    } else if (how == "throw") {
        token = std::make_unique<mk::CancelToken>([is_due]() -> bool {
            if (is_due()) throw std::out_of_range("from the poll");
            return false;
        });
    } else {
        token = std::make_unique<mk::CancelToken>();
    }
    std::thread other([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (how == "cancel") token->cancel();
    });
    // The second call shows that a cancelled token also stops the requests that were still waiting.
    for (int call = 0; call < 2; ++call) {
        const auto t0 = Clock::now();
        std::string outcome = "ok";
        try {
            mk::CancelScope scope(*token);
            client.chat(messages);
        } catch (const mk::RequestCancelledError &) {
            outcome = "cancelled";
        } catch (const std::exception & e) {
            outcome = e.what();
        }
        std::cout << nlohmann::json{{"outcome", outcome}, {"seconds", seconds_since(t0)}}.dump() << std::endl;
    }
    other.join();
    return 0;
}
