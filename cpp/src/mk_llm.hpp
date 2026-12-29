#pragma once

#include <nlohmann/json.hpp>

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mk {

constexpr const char * kOpenCodeGoBase = "https://opencode.ai/inference/go";
constexpr double kMaxRetryAfterS = 60.0;  // longest wait that a server can ask for

class BillingViolationError : public std::runtime_error { using std::runtime_error::runtime_error; };
class LLMRequestError : public std::runtime_error { using std::runtime_error::runtime_error; };
class RequestCancelledError : public LLMRequestError { using LLMRequestError::LLMRequestError; };

// Stops requests from another thread: cancel() ends their waits at once and a running transfer within about a second
// (on Windows when the next part of the reply arrives or the time limit passes).
class CancelToken {
public:
    // `poll`, when given, is asked on the requesting thread at least about once per second. True cancels like cancel(),
    // and an exception ends the request and reaches its caller.
    explicit CancelToken(std::function<bool()> poll = nullptr) : poll_(std::move(poll)) {}

    void cancel();
    bool cancelled();
    // Waits for the given time and returns true, or returns false as soon as the token is cancelled.
    bool wait_for(double seconds);

private:
    std::function<bool()> poll_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool cancelled_ = false;
};

// Applies a token to all requests that the current thread makes while the scope exists. The innermost scope counts.
class CancelScope {
public:
    explicit CancelScope(CancelToken & token);
    ~CancelScope();
    CancelScope(const CancelScope &) = delete;
    CancelScope & operator=(const CancelScope &) = delete;

    // The token that counts on the current thread, or null.
    static CancelToken * current();

private:
    CancelToken * outer_;
};

struct LLMConfig {
    std::string provider = "openai_compatible";
    std::string base_url = "https://api.openai.com/v1";
    std::string model = "deepseek-flash";
    std::string fast_model;
    std::string api_key;           // explicit key (if empty, read env api_key_env + .env)
    std::string api_key_env = "OPENAI_API_KEY";
    std::optional<std::string> reasoning_effort;
    std::string json_schema_mode = "strict";  // strict | json_object | prompt
    std::map<std::string, std::string> extra_headers;
    std::string user_agent = "memkernel/1.0";
    double timeout_s = 90.0;       // limit for a whole reply, and for the silence within a streamed one
    int32_t max_retries = 4;
    double min_interval_s = 0.02;
    bool use_cache = false;
    std::string cache_dir = ".memkernel_cache/llm";
    std::string audit_path = ".memkernel_cache/llm_audit.jsonl";
    std::string default_session_id = "memkernel-default";
    bool enforce_go_billing = false;
    std::string usage_url;
};

struct LLMResponse {
    std::string content;
    std::string model;
    std::string finish_reason = "stop";
    nlohmann::json tool_calls = nlohmann::json::array();
    int64_t prompt_tokens = 0;
    int64_t completion_tokens = 0;
    int64_t reasoning_tokens = 0;
    int64_t cached_tokens = 0;
    std::string billing_source;
    double cost = 0.0;
    double allowance_usd = 0.0;
    double latency_ms = 0.0;
    bool from_cache = false;
    nlohmann::json raw_usage = nlohmann::json::object();

    nlohmann::json to_cache_json() const;
    static LLMResponse from_cache_json(const nlohmann::json & j);
};

struct ChatRequestOptions {
    std::string model;                          // empty -> config default
    int32_t max_tokens = 512;
    double temperature = 0.0;
    std::optional<nlohmann::json> response_format;
    std::optional<nlohmann::json> tools;
    std::optional<nlohmann::json> tool_choice;
    std::string session_id;                     // empty -> config default
    std::optional<std::string> reasoning_effort;
    std::optional<bool> use_cache;              // nullopt -> config default
    std::string tag;
};

// Parse JSON dict tolerating fenced markdown blocks (matches llm.py:_extract_json_object).
std::optional<nlohmann::json> extract_json_object(const std::string & text);

// Assert OpenCode Go billing metadata (billing_source in {"go","go-plus"} and cost == 0.0).
struct GoBillingInfo {
    std::string billing_source;
    double cost = 0.0;
    double allowance_usd = 0.0;
};
GoBillingInfo verify_go_billing(const nlohmann::json & usage);

// Returns the exact Python-compatible SHA-256 cache key over canonical sorted compact JSON payload.
std::string llm_cache_key(const nlohmann::json & payload);

struct ReplyReader;

class LLMClient {
public:
    // Optional intercept callback: return a response to short-circuit cache/HTTP (for mocks, host LLM, or stubs).
    using OverrideFn = std::function<std::optional<LLMResponse>(
        const nlohmann::json & /*payload*/,
        const std::string & /*cache_key*/,
        const std::string & /*tag*/
    )>;
    using StreamDeltaFn = std::function<void(const std::string & /*delta*/)>;

    explicit LLMClient(const LLMConfig & cfg, OverrideFn override_fn = nullptr);

    const LLMConfig & config() const { return cfg_; }
    const std::string & chat_url() const { return chat_url_; }
    void set_override_handler(OverrideFn fn) {
        std::lock_guard<std::mutex> lk(mu_);
        override_fn_ = std::move(fn);
    }

    LLMResponse chat(const nlohmann::json & messages, const ChatRequestOptions & opts = {});

    std::pair<std::optional<nlohmann::json>, LLMResponse> chat_json(
        const nlohmann::json & messages,
        const std::string & schema_name,
        const nlohmann::json & schema,
        const ChatRequestOptions & opts = {}
    );

    LLMResponse chat_stream(
        const nlohmann::json & messages,
        const StreamDeltaFn & on_delta,
        const ChatRequestOptions & opts = {}
    );

    nlohmann::json get_usage();
    nlohmann::json stats_json() const;

private:
    // Describes how a call differs from a plain chat().
    struct CallMode {
        bool stream = false;
        const nlohmann::json * schema = nullptr;  // a reply without a JSON object of this shape must not be cached
        const StreamDeltaFn * on_delta = nullptr;
    };

    LLMResponse run(const nlohmann::json & messages, const ChatRequestOptions & opts, const CallMode & mode);
    // Returns the key of the configuration or of the environment, which may be empty, or nothing if neither names one.
    std::optional<std::string> configured_api_key() const;
    std::string resolve_api_key() const;
    std::string cache_file_path(const std::string & model, const std::string & key) const;
    void write_cache(const std::string & file, const LLMResponse & resp);
    nlohmann::json build_payload(const nlohmann::json & messages, const ChatRequestOptions & opts) const;
    std::vector<std::string> build_headers(const std::string & session_id) const;
    void request(
        const std::string & url,
        const nlohmann::json * payload,
        const std::string & session_id,
        ReplyReader & reader
    );
    double reserve_slot();
    void record(const LLMResponse & resp, const std::string & session_id, const std::string & tag);
    void record_audit(const LLMResponse & resp, const std::string & session_id, const std::string & tag) const;
    // Returns how a usage object breaks the billing rule, or nothing. After one that names a charge no request is sent.
    std::string find_billing_violation(const nlohmann::json & usage);

    LLMConfig cfg_;
    std::string base_url_;
    std::string chat_url_;
    OverrideFn override_fn_;

    mutable std::mutex mu_;
    mutable std::mutex audit_mu_;
    double next_slot_s_ = 0.0;       // earliest start of the next request
    std::string billing_violation_;  // the first one that names a charge; no request is sent after it

    int64_t n_live_calls_ = 0;
    int64_t n_cache_hits_ = 0;
    int64_t n_cache_write_errors_ = 0;
    int64_t total_prompt_tokens_ = 0;
    int64_t total_completion_tokens_ = 0;
    int64_t total_reasoning_tokens_ = 0;
    int64_t total_cached_tokens_ = 0;
    double total_allowance_usd_ = 0.0;
    double total_cost_usd_ = 0.0;
    std::vector<double> live_latencies_ms_;
};

}  // namespace mk
