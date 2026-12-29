// Sends requests with the billing guard on and prints one JSON line per step. tests/test_llm_client.py builds it with a
// base URL that allows a server on 127.0.0.1. Usage: llm_billing_driver CHAT_URL AUDIT_PATH MAX_RETRIES chat|stream...
#include "mk_llm.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    mk::LLMConfig cfg;
    cfg.base_url = argv[1];
    cfg.audit_path = argv[2];
    cfg.max_retries = std::atoi(argv[3]);
    cfg.model = "m";
    cfg.api_key = "DUMMY";
    cfg.timeout_s = 5.0;
    cfg.enforce_go_billing = true;
    mk::LLMClient client(cfg);
    const nlohmann::json messages = {{{"role", "user"}, {"content", "hello"}}};
    for (int i = 4; i < argc; ++i) {
        std::string outcome = "ok";
        try {
            if (std::string(argv[i]) == "stream") client.chat_stream(messages, nullptr);
            else client.chat(messages);
        } catch (const mk::BillingViolationError &) {
            outcome = "billing";
        } catch (const mk::LLMRequestError &) {
            outcome = "request";
        } catch (const std::exception & e) {
            outcome = e.what();
        }
        std::cout << nlohmann::json{{"outcome", outcome}, {"stats", client.stats_json()}}.dump() << std::endl;
    }
    return 0;
}
