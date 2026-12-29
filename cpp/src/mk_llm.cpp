#include "mk_llm.hpp"
#include "mk_text.hpp"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <winhttp.h>
#else
#  include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <thread>

namespace mk {

using json = nlohmann::json;

namespace {

constexpr const char * kTimeoutError = "Timeout was reached";  // the words of libcurl
constexpr const char * kSessionHeader = "x-opencode-session";

#ifdef _WIN32
// ================================================================ Native Windows WinHTTP transport
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string wide_to_utf8(const std::wstring & ws) {
    if (ws.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "";
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), n, nullptr, nullptr);
    return out;
}

std::string win32_error_str(DWORD err) {
    if (err == ERROR_WINHTTP_TIMEOUT) return kTimeoutError;
    return "WinHTTP error " + std::to_string(static_cast<unsigned long>(err));
}

struct WinHttpHandle {
    HINTERNET h = nullptr;
    WinHttpHandle() = default;
    explicit WinHttpHandle(HINTERNET handle) : h(handle) {}
    ~WinHttpHandle() {
        if (h) WinHttpCloseHandle(h);
    }
    WinHttpHandle(const WinHttpHandle &) = delete;
    WinHttpHandle & operator=(const WinHttpHandle &) = delete;
    HINTERNET get() const { return h; }
    explicit operator bool() const { return h != nullptr; }
};

struct ParsedWinUrl {
    bool is_https = false;
    std::wstring host;
    INTERNET_PORT port = INTERNET_DEFAULT_HTTP_PORT;
    std::wstring path_and_query;
};

ParsedWinUrl parse_winhttp_url(const std::string & url) {
    std::wstring url_w = utf8_to_wide(url);
    std::vector<wchar_t> host_buf(url_w.size() + 2, L'\0');
    std::vector<wchar_t> path_buf(url_w.size() + 2, L'\0');
    std::vector<wchar_t> extra_buf(url_w.size() + 2, L'\0');

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.lpszHostName = host_buf.data();
    uc.dwHostNameLength = static_cast<DWORD>(host_buf.size());
    uc.lpszUrlPath = path_buf.data();
    uc.dwUrlPathLength = static_cast<DWORD>(path_buf.size());
    uc.lpszExtraInfo = extra_buf.data();
    uc.dwExtraInfoLength = static_cast<DWORD>(extra_buf.size());

    if (!WinHttpCrackUrl(url_w.c_str(), static_cast<DWORD>(url_w.size()), 0, &uc)) {
        throw LLMRequestError("invalid URL for WinHTTP: " + url + " (" + win32_error_str(GetLastError()) + ")");
    }
    ParsedWinUrl out;
    out.is_https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    out.host.assign(uc.lpszHostName, uc.dwHostNameLength);
    out.port = uc.nPort;
    out.path_and_query.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) {
        out.path_and_query.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    }
    if (out.path_and_query.empty()) out.path_and_query = L"/";
    return out;
}

std::wstring build_winhttp_headers(const std::vector<std::string> & hdr_lines) {
    std::wstring out;
    for (const auto & h : hdr_lines) {
        std::string low = h.substr(0, std::min<size_t>(11, h.size()));
        for (char & c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (low == "user-agent:") continue;
        out += utf8_to_wide(h);
        out += L"\r\n";
    }
    return out;
}
#else
// ================================================================ Dynamic libcurl loader
// Standard frozen ABI values from <curl/curl.h>
constexpr int kCurlGlobalDefault         = 3;
constexpr int kCurleOk                   = 0;
constexpr int kCurloptWriteData          = 10001;
constexpr int kCurloptUrl                = 10002;
constexpr int kCurloptPostFields         = 10015;
constexpr int kCurloptUserAgent          = 10018;
constexpr int kCurloptHttpHeader         = 10023;
constexpr int kCurloptHeaderData         = 10029;
constexpr int kCurloptWriteFunction      = 20011;
constexpr int kCurloptHeaderFunction     = 20079;
constexpr int kCurloptXferInfoData       = 10057;
constexpr int kCurloptXferInfoFunction   = 20219;
constexpr int kCurloptNoProgress         = 43;
constexpr int kCurloptPost               = 47;
constexpr int kCurloptPostFieldSize      = 60;
constexpr int kCurloptHttpGet            = 80;
constexpr int kCurloptNoSignal           = 99;
constexpr int kCurloptTimeoutMs          = 155;
constexpr int kCurloptConnectTimeoutMs   = 156;
constexpr int kCurlinfoResponseCode      = 0x200002;

struct curl_slist;
using CURL = void;

struct CurlApi {
    void * handle = nullptr;
    int (*global_init)(long) = nullptr;
    CURL * (*easy_init)() = nullptr;
    void (*easy_cleanup)(CURL *) = nullptr;
    int (*easy_setopt)(CURL *, int, ...) = nullptr;
    int (*easy_perform)(CURL *) = nullptr;
    int (*easy_getinfo)(CURL *, int, ...) = nullptr;
    const char * (*easy_strerror)(int) = nullptr;
    curl_slist * (*slist_append)(curl_slist *, const char *) = nullptr;
    void (*slist_free_all)(curl_slist *) = nullptr;

    static const CurlApi & get() {
        static CurlApi api = load();
        return api;
    }

private:
    static CurlApi load() {
        CurlApi a;
#ifdef __APPLE__
        // The system copy lives in the dyld shared cache: dlopen finds it although no file exists on disk.
        static const char * const kLibs[] = {"/usr/lib/libcurl.4.dylib", "libcurl.4.dylib", "libcurl.dylib"};
#else
        static const char * const kLibs[] = {"libcurl.so.4", "libcurl.so", "libcurl-gnutls.so.4"};
#endif
        for (const char * name : kLibs) {
            a.handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (a.handle) break;
        }
        if (!a.handle) {
            throw LLMRequestError("failed to load the libcurl shared library needed for LLM HTTP(S) requests");
        }
        auto load_sym = [&](const char * sym) {
            void * p = dlsym(a.handle, sym);
            if (!p) throw LLMRequestError(std::string("missing libcurl symbol: ") + sym);
            return p;
        };
        a.global_init   = reinterpret_cast<decltype(a.global_init)>(load_sym("curl_global_init"));
        a.easy_init     = reinterpret_cast<decltype(a.easy_init)>(load_sym("curl_easy_init"));
        a.easy_cleanup  = reinterpret_cast<decltype(a.easy_cleanup)>(load_sym("curl_easy_cleanup"));
        a.easy_setopt   = reinterpret_cast<decltype(a.easy_setopt)>(load_sym("curl_easy_setopt"));
        a.easy_perform  = reinterpret_cast<decltype(a.easy_perform)>(load_sym("curl_easy_perform"));
        a.easy_getinfo  = reinterpret_cast<decltype(a.easy_getinfo)>(load_sym("curl_easy_getinfo"));
        a.easy_strerror = reinterpret_cast<decltype(a.easy_strerror)>(load_sym("curl_easy_strerror"));
        a.slist_append  = reinterpret_cast<decltype(a.slist_append)>(load_sym("curl_slist_append"));
        a.slist_free_all = reinterpret_cast<decltype(a.slist_free_all)>(load_sym("curl_slist_free_all"));
        a.global_init(kCurlGlobalDefault);
        return a;
    }
};
#endif

double monotonic_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

std::string now_str() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm_buf);
    return std::string(buf);
}

void atomic_replace_file(const std::filesystem::path & tmp, const std::filesystem::path & dst) {
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code ec;
        std::filesystem::remove(dst, ec);
        std::filesystem::rename(tmp, dst);
    }
#else
    std::filesystem::rename(tmp, dst);
#endif
}

double py_round(double x, int nd) {
    double p = 1.0;
    for (int i = 0; i < nd; ++i) p *= 10.0;
    return std::nearbyint(x * p) / p;
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

std::string trim(const std::string & s) {
    static const char * const kSpace = " \t\r\n";
    const size_t first = s.find_first_not_of(kSpace);
    return first == std::string::npos ? "" : s.substr(first, s.find_last_not_of(kSpace) - first + 1);
}

// Returns the start of a text from outside as valid UTF-8, fit for an error message.
std::string excerpt(const std::string & text, size_t max_codepoints) {
    const std::string quoted = json(text).dump(-1, ' ', false, json::error_handler_t::replace);
    return utf8_slice_codepoints(json::parse(quoted).get<std::string>(), max_codepoints);
}

// ================================================================ Fields of JSON from outside
// A missing field reads as null, and a field of an unexpected type as the fallback.
const json & field(const json & obj, const char * key) {
    static const json none;
    if (!obj.is_object()) return none;
    const auto it = obj.find(key);
    return it == obj.end() ? none : *it;
}

const json & first_choice(const json & reply) {
    static const json none;
    const json & choices = field(reply, "choices");
    return choices.is_array() && !choices.empty() ? choices[0] : none;
}

std::string text_or(const json & v, const std::string & fallback) {
    return v.is_string() ? v.get<std::string>() : fallback;
}

double number_or(const json & v, double fallback) {
    return v.is_number() ? v.get<double>() : fallback;
}

int64_t count_or_zero(const json & v) {
    constexpr double kMax = 9.0e15;  // exact as a double
    const double d = number_or(v, 0.0);
    return d > 0.0 && d < kMax ? static_cast<int64_t>(d) : 0;
}

// ================================================================ API keys of a .env file
constexpr const char * kKeySuffix = "_API_KEY";

// Returns the value of a .env line without its quotes or its comment (same rules as memkernel/common.py).
std::string dotenv_value(const std::string & raw) {
    const std::string v = trim(raw);
    if (v.empty() || v[0] == '#') return "";
    if (v[0] == '"' || v[0] == '\'') {
        const size_t end = v.find(v[0], 1);
        if (end != std::string::npos) return v.substr(1, end - 1);
    }
    return trim(v.substr(0, std::min(v.find(" #"), v.find("\t#"))));
}

// Returns the API keys of the .env file in the current folder, which is read once. The file belongs to whoever wrote
// that folder, so every other name in it is ignored.
const std::map<std::string, std::string> & dotenv_keys() {
    static const std::map<std::string, std::string> keys = [] {
        std::map<std::string, std::string> found;
        std::ifstream ifs(".env");
        std::string line;
        for (bool first = true; std::getline(ifs, line); first = false) {
            if (first && starts_with(line, "\xEF\xBB\xBF")) line.erase(0, 3);
            const size_t eq = line.find('=');
            if (eq == std::string::npos || line.find('\0') != std::string::npos) continue;
            std::string name = trim(line.substr(0, eq));
            if (starts_with(name, "export ")) name = trim(name.substr(7));
            if (name.empty() || name[0] == '#' || !ends_with(name, kKeySuffix)) continue;
            const std::string value = dotenv_value(line.substr(eq + 1));
            if (!value.empty()) found.emplace(name, value);
        }
        return found;
    }();
    return keys;
}

// ================================================================ Billing
// Reads the billing fields of a usage object. A cost of -1 means that the reply names none.
GoBillingInfo read_go_billing(const json & usage) {
    const json & oc = field(usage, "opencode");
    GoBillingInfo info;
    info.billing_source = text_or(field(oc, "billing_source"), "");
    info.cost = number_or(field(oc, "cost"), number_or(field(usage, "cost"), -1.0));
    for (const char * k : {"allowance", "allowance_usd", "usage_usd"}) {
        if (field(oc, k).is_number()) {
            info.allowance_usd = field(oc, k).get<double>();
            break;
        }
    }
    return info;
}

bool is_go_source(const std::string & billing_source) {
    return billing_source == "go" || billing_source == "go-plus";
}

// Returns whether a usage object names a charge outside the plan. A missing field names none, an unreadable one does.
bool names_charge(const json & usage) {
    const json & oc = field(usage, "opencode");
    for (const json * cost : {&field(oc, "cost"), &field(usage, "cost")}) {
        if (!cost->is_null() && (!cost->is_number() || cost->get<double>() != 0.0)) return true;
    }
    const json & source = field(oc, "billing_source");
    return !source.is_null() && source != json("") && !is_go_source(text_or(source, ""));
}

// ================================================================ Request headers
// Throws if a header could end early and start another. Names the header, never its value, which may be a key.
void check_header(const std::string & name, const std::string & value) {
    static const std::string kUnsafe("\r\n\0", 3);
    if (name.find_first_of(kUnsafe) != std::string::npos) {
        throw std::invalid_argument("the name of an LLM request header contains a line break or NUL");
    }
    if (value.find_first_of(kUnsafe) != std::string::npos) {
        throw std::invalid_argument("LLM request header " + name + " contains a line break or NUL");
    }
}

// ================================================================ Retry rules
bool is_transient(long status) {
    return status == 429 || status == 500 || status == 502 || status == 503 || status == 504;
}

// Returns how long to wait before the next attempt: what the server asks for, up to a limit, or a growing pause.
double retry_delay_s(int32_t attempt, const std::string & retry_after) {
    const bool in_seconds = !retry_after.empty() &&
        std::all_of(retry_after.begin(), retry_after.end(), [](char c) { return c >= '0' && c <= '9'; });
    if (in_seconds) {
        double asked = 0.0;
        for (char c : retry_after) asked = std::min(kMaxRetryAfterS, asked * 10.0 + (c - '0'));
        return asked;
    }
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> jitter(0.1, 0.5);
    return std::min(20.0, std::pow(1.5, attempt) + jitter(rng));
}

thread_local CancelToken * t_cancel = nullptr;

}  // namespace

// ================================================================ Cancellation
void CancelToken::cancel() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        cancelled_ = true;
    }
    cv_.notify_all();
}

bool CancelToken::cancelled() {
    if (poll_ && poll_()) cancel();
    std::lock_guard<std::mutex> lk(mu_);
    return cancelled_;
}

bool CancelToken::wait_for(double seconds) {
    constexpr double kPollS = 0.1;
    const double end = monotonic_sec() + seconds;
    while (!cancelled()) {
        const double left = end - monotonic_sec();
        if (left <= 0.0) return true;
        std::unique_lock<std::mutex> lk(mu_);
        if (!cancelled_) cv_.wait_for(lk, std::chrono::duration<double>(poll_ ? std::min(left, kPollS) : left));
    }
    return false;
}

CancelScope::CancelScope(CancelToken & token) : outer_(t_cancel) { t_cancel = &token; }
CancelScope::~CancelScope() { t_cancel = outer_; }
CancelToken * CancelScope::current() { return t_cancel; }

// ================================================================ Replies
// Collects one reply, whole or streamed, and knows whether it is complete.
struct ReplyReader {
    explicit ReplyReader(
        bool stream_ = false, const LLMClient::StreamDeltaFn * on_delta_ = nullptr, bool need_usage_ = false
    ) : stream(stream_), on_delta(on_delta_), need_usage(need_usage_) {}

    // Forgets everything that an earlier attempt received.
    void reset() { *this = ReplyReader(stream, on_delta, need_usage); }

    // Takes the next bytes and returns whether the transfer should go on. Throws nothing: C code calls it.
    bool feed(long status, const char * data, size_t n) {
        try {
            if (status < 200 || status >= 300) {
                body.append(data, std::min(n, kMaxErrorBody - std::min(kMaxErrorBody, body.size())));
                return true;
            }
            body.append(data, n);
            if (!stream) return true;
            for (size_t nl; error.empty() && (nl = body.find('\n', n_read)) != std::string::npos; n_read = nl + 1) {
                read_line(body.substr(n_read, nl - n_read));
            }
            if (has_events) {  // until then the body may turn out to be a whole reply
                body.erase(0, n_read);
                n_read = 0;
            }
            return error.empty();
        } catch (...) {
            failure = std::current_exception();
            return false;
        }
    }

    // Returns why the transfer has to stop now, or nothing. A stream may take any time as long as its events keep
    // coming; comments that only keep the connection open do not count. Throws nothing: C code calls it.
    const char * stop_reason(CancelToken & token, double limit_s) {
        try {
            if (token.cancelled()) return "cancelled";
        } catch (...) {
            failure = std::current_exception();
            return "stopped";
        }
        return monotonic_sec() - heard_at > limit_s ? kTimeoutError : nullptr;
    }

    // Returns whether the provider has already worked on this reply, so that it is paid for and must not be repeated.
    // Reasoning and tool calls count like visible text.
    bool is_paid() const { return has_choice || !usage.empty(); }

    // Returns whether the reply came as one JSON object. Some servers answer a stream request that way.
    bool is_whole() const { return !stream || !reply.is_null(); }

    // Ends a reply that arrived with a success status, and returns what is wrong with it, or nothing.
    std::string finish() {
        if (stream) {
            read_line(body.substr(n_read));
            if (!has_events) {
                json whole = json::parse(body, nullptr, false);
                if (first_choice(whole).is_object() || !field(whole, "usage").empty()) {
                    reply = std::move(whole);
                    return "";
                }
            }
            if (error.empty() && !complete()) error = "the stream ended before the reply was complete";
            return error;
        }
        try {
            reply = json::parse(body);
        } catch (const json::exception & e) {
            error = std::string("JSON parse error: ") + e.what();
        }
        return error;
    }

    // Returns the reply, or what has arrived of a stream that broke off.
    LLMResponse response(const std::string & requested_model, bool go) const {
        LLMResponse r;
        const json & use = is_whole() ? field(reply, "usage") : usage;
        if (use.is_object()) r.raw_usage = use;
        r.prompt_tokens = count_or_zero(field(use, "prompt_tokens"));
        r.completion_tokens = count_or_zero(field(use, "completion_tokens"));
        r.reasoning_tokens = count_or_zero(field(field(use, "completion_tokens_details"), "reasoning_tokens"));
        r.cached_tokens = count_or_zero(field(field(use, "prompt_tokens_details"), "cached_tokens"));
        if (go) {
            const GoBillingInfo bill = read_go_billing(use);
            r.billing_source = bill.billing_source;
            r.cost = std::max(0.0, bill.cost);
            r.allowance_usd = bill.allowance_usd;
        } else {
            r.billing_source = text_or(field(field(use, "opencode"), "billing_source"), "standard");
            r.cost = number_or(field(use, "cost"), 0.0);
        }
        if (!is_whole()) {
            r.content = content;
            r.model = model.empty() ? requested_model : model;
            r.finish_reason = !complete() ? "incomplete" : finish_reason.empty() ? "stop" : finish_reason;
        } else {
            const json & choice = first_choice(reply);
            const json & msg = field(choice, "message");
            r.content = text_or(field(msg, "content"), "");
            r.model = text_or(field(reply, "model"), requested_model);
            r.finish_reason = text_or(field(choice, "finish_reason"), "stop");
            if (field(msg, "tool_calls").is_array()) r.tool_calls = field(msg, "tool_calls");
        }
        return r;
    }

    bool stream;
    const LLMClient::StreamDeltaFn * on_delta;
    bool need_usage;             // a stream without it is only complete after its end mark
    std::exception_ptr failure;  // what a callback threw
    std::string error;           // why the reply is of no use
    std::string body;            // bytes that may still be needed; of an HTTP error the start of the text
    size_t n_read = 0;           // how many of them were searched for events
    json reply;                  // a reply that was not streamed
    bool has_events = false;
    bool has_choice = false;     // an event of the stream brought a part of the answer
    std::string content;         // the text of a stream so far
    std::string model;
    std::string finish_reason;
    json usage;
    bool done = false;           // the stream sent its end mark
    double heard_at = monotonic_sec();  // when the request began, or the last event of a stream arrived

private:
    static constexpr size_t kMaxErrorBody = 4096;

    bool complete() const { return done || (!finish_reason.empty() && !(need_usage && usage.empty())); }

    void read_line(const std::string & line) {
        if (done || !starts_with(line, "data:")) return;
        const std::string data = trim(line.substr(5));
        if (data.empty()) return;
        has_events = true;
        read_event(data);
        heard_at = monotonic_sec();  // after the callback, whose time is not the server's
    }

    void read_event(const std::string & data) {
        if (data == "[DONE]") {
            done = true;
            return;
        }
        json event;
        try {
            event = json::parse(data);
        } catch (const json::exception & e) {
            error = std::string("unreadable event in the stream: ") + e.what();
            return;
        }
        const json & err = field(event, "error");
        if (!err.is_null()) {
            error = "error event in the stream: " + err.dump(-1, ' ', false, json::error_handler_t::replace);
            return;
        }
        if (field(event, "usage").is_object()) usage = field(event, "usage");
        model = text_or(field(event, "model"), model);
        const json & choice = first_choice(event);
        has_choice = has_choice || choice.is_object();
        const std::string reason = text_or(field(choice, "finish_reason"), "");
        if (!reason.empty()) finish_reason = reason;
        const std::string piece = text_or(field(field(choice, "delta"), "content"), "");
        if (piece.empty()) return;
        content += piece;
        if (on_delta && *on_delta) (*on_delta)(piece);
    }
};

namespace {

// ================================================================ One HTTP request
struct HttpRequest {
    const std::string & url;
    const std::string * body;  // nullptr: GET
    std::vector<std::string> headers;
    std::string user_agent;
    double timeout_s;
};

struct HttpResult {
    long status = 0;
    std::string retry_after;
    std::string error;  // empty when the transfer reached its end
};

int timeout_ms(const HttpRequest & req) {
    return static_cast<int>(std::min(2.0e9, std::max(1000.0, req.timeout_s * 1000.0)));
}

constexpr int kMaxConnectMs = 15000;

#ifdef _WIN32
HttpResult http_send(const HttpRequest & req, CancelToken & token, ReplyReader & reader) {
    HttpResult out;
    const auto failed = [&out]() {
        out.error = win32_error_str(GetLastError());
        return out;
    };
    const ParsedWinUrl parsed = parse_winhttp_url(req.url);
    const std::wstring agent = utf8_to_wide(req.user_agent.empty() ? "memkernel/1.0" : req.user_agent);
    const std::wstring headers = build_winhttp_headers(req.headers);
    const int limit_ms = timeout_ms(req);
    const int connect_ms = std::min(kMaxConnectMs, limit_ms);

    WinHttpHandle session(WinHttpOpen(
        agent.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session) {
        session.h = WinHttpOpen(
            agent.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    }
    if (!session) return failed();
    WinHttpSetTimeouts(session.get(), connect_ms, connect_ms, limit_ms, limit_ms);
    WinHttpHandle connection(WinHttpConnect(session.get(), parsed.host.c_str(), parsed.port, 0));
    if (!connection) return failed();
    WinHttpHandle request(WinHttpOpenRequest(
        connection.get(), req.body ? L"POST" : L"GET", parsed.path_and_query.c_str(), nullptr,
        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, parsed.is_https ? WINHTTP_FLAG_SECURE : 0));
    if (!request) return failed();
    if (!headers.empty()) {
        WinHttpAddRequestHeaders(
            request.get(), headers.c_str(), static_cast<DWORD>(headers.size()),
            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }
    const bool has_body = req.body && !req.body->empty();
    LPVOID send_ptr = has_body ? const_cast<char *>(req.body->data()) : WINHTTP_NO_REQUEST_DATA;
    const DWORD send_len = has_body ? static_cast<DWORD>(req.body->size()) : 0;
    if (!WinHttpSendRequest(request.get(), WINHTTP_NO_ADDITIONAL_HEADERS, 0, send_ptr, send_len, send_len, 0) ||
        !WinHttpReceiveResponse(request.get(), nullptr)) {
        return failed();
    }

    DWORD status = 0;
    DWORD status_size = sizeof(status);
    WinHttpQueryHeaders(
        request.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_size, WINHTTP_NO_HEADER_INDEX);
    out.status = static_cast<long>(status);
    wchar_t wait[64]{};
    DWORD wait_size = sizeof(wait) - sizeof(wchar_t);  // the last character stays the end mark
    if (WinHttpQueryHeaders(
            request.get(), WINHTTP_QUERY_RETRY_AFTER, WINHTTP_HEADER_NAME_BY_INDEX, wait, &wait_size,
            WINHTTP_NO_HEADER_INDEX)) {
        out.retry_after = trim(wide_to_utf8(wait));
    }

    char chunk[4096];
    for (DWORD n = 0;;) {
        if (const char * reason = reader.stop_reason(token, limit_ms / 1000.0)) {
            out.error = reason;
            return out;
        }
        if (!WinHttpReadData(request.get(), chunk, sizeof(chunk), &n)) return failed();
        if (n == 0) return out;
        if (!reader.feed(out.status, chunk, static_cast<size_t>(n))) {
            out.error = "stopped";
            return out;
        }
    }
}
#else
struct CurlTransfer {
    const CurlApi & api;
    CURL * easy;
    CancelToken & token;
    ReplyReader & reader;
    double limit_s;
    std::string retry_after;
    std::string stopped;  // why this side ended the transfer
};

size_t curl_body_cb(char * ptr, size_t size, size_t nmemb, void * userdata) {
    auto & t = *static_cast<CurlTransfer *>(userdata);
    long status = 0;
    t.api.easy_getinfo(t.easy, kCurlinfoResponseCode, &status);
    return t.reader.feed(status, ptr, size * nmemb) ? size * nmemb : 0;
}

size_t curl_header_cb(char * ptr, size_t size, size_t nmemb, void * userdata) {
    static const std::string kName = "retry-after:";
    const std::string line(ptr, size * nmemb);
    std::string name = line.substr(0, kName.size());
    for (char & c : name) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (name == kName) static_cast<CurlTransfer *>(userdata)->retry_after = trim(line.substr(kName.size()));
    return size * nmemb;
}

int curl_progress_cb(void * userdata, int64_t, int64_t, int64_t, int64_t) {
    auto & t = *static_cast<CurlTransfer *>(userdata);
    const char * reason = t.reader.stop_reason(t.token, t.limit_s);
    if (!reason) return 0;
    t.stopped = reason;
    return 1;
}

HttpResult http_send(const HttpRequest & req, CancelToken & token, ReplyReader & reader) {
    const auto & curl = CurlApi::get();
    CURL * easy = curl.easy_init();
    if (!easy) throw LLMRequestError("curl_easy_init failed");
    curl_slist * headers = nullptr;
    for (const auto & h : req.headers) headers = curl.slist_append(headers, h.c_str());
    const long limit_ms = timeout_ms(req);
    CurlTransfer transfer{curl, easy, token, reader, limit_ms / 1000.0, "", ""};

    curl.easy_setopt(easy, kCurloptUrl, req.url.c_str());
    curl.easy_setopt(easy, kCurloptHttpHeader, headers);
    curl.easy_setopt(easy, kCurloptUserAgent, req.user_agent.c_str());
    curl.easy_setopt(easy, kCurloptWriteFunction, curl_body_cb);
    curl.easy_setopt(easy, kCurloptWriteData, &transfer);
    curl.easy_setopt(easy, kCurloptHeaderFunction, curl_header_cb);
    curl.easy_setopt(easy, kCurloptHeaderData, &transfer);
    curl.easy_setopt(easy, kCurloptXferInfoFunction, curl_progress_cb);
    curl.easy_setopt(easy, kCurloptXferInfoData, &transfer);
    curl.easy_setopt(easy, kCurloptNoProgress, 0L);
    curl.easy_setopt(easy, kCurloptNoSignal, 1L);
    curl.easy_setopt(easy, kCurloptConnectTimeoutMs, std::min<long>(kMaxConnectMs, limit_ms));
    // The progress callback runs only about once per second, so the limit of a whole reply is kept by libcurl itself.
    if (!reader.stream) curl.easy_setopt(easy, kCurloptTimeoutMs, limit_ms);
    if (req.body) {
        curl.easy_setopt(easy, kCurloptPost, 1L);
        curl.easy_setopt(easy, kCurloptPostFields, req.body->data());
        curl.easy_setopt(easy, kCurloptPostFieldSize, static_cast<long>(req.body->size()));
    } else {
        curl.easy_setopt(easy, kCurloptHttpGet, 1L);
    }

    HttpResult out;
    const int rc = curl.easy_perform(easy);
    if (rc != kCurleOk) out.error = transfer.stopped.empty() ? curl.easy_strerror(rc) : transfer.stopped;
    curl.easy_getinfo(easy, kCurlinfoResponseCode, &out.status);
    curl.slist_free_all(headers);
    curl.easy_cleanup(easy);
    out.retry_after = std::move(transfer.retry_after);
    return out;
}
#endif

// ================================================================ Reply cache
// Reads a cached reply. A file that cannot be read counts as absent, and the next reply replaces it.
std::optional<LLMResponse> read_cache(const std::string & file) {
    std::ifstream ifs(file);
    if (!ifs) return std::nullopt;
    try {
        const json cached = json::parse(ifs);
        if (field(cached, "content").is_string()) return LLMResponse::from_cache_json(cached);
    } catch (const json::exception &) {
    }
    return std::nullopt;
}

// Returns whether a value has a type of JSON Schema, which may be a list of types. Without a type any value fits.
bool has_type(const json & value, const json & type) {
    if (type.is_array()) {
        return std::any_of(type.begin(), type.end(), [&value](const json & t) { return has_type(value, t); });
    }
    const std::string name = text_or(type, "");
    if (name == "integer") return value.is_number() && std::trunc(value.get<double>()) == value.get<double>();
    return name.empty() || name == value.type_name();
}

// Returns whether an object has the fields that a schema requires. Looks only at their type, not into them.
bool has_required_fields(const json & obj, const json & schema) {
    const json & required = field(schema, "required");
    return !required.is_array() || std::all_of(required.begin(), required.end(), [&](const json & name) {
        if (!name.is_string()) return true;
        const std::string key = name.get<std::string>();
        return obj.contains(key) && has_type(obj[key], field(field(field(schema, "properties"), key.c_str()), "type"));
    });
}

// Returns whether a reply is worth repeating. With a schema, its JSON object must have the required fields.
bool is_cacheable(const LLMResponse & resp, const json * schema) {
    if (resp.finish_reason == "length" || (resp.content.empty() && resp.tool_calls.empty())) return false;
    if (!schema) return true;
    const auto obj = extract_json_object(resp.content);
    return obj && has_required_fields(*obj, *schema);
}

}  // namespace

// ================================================================ LLMResponse serialization
json LLMResponse::to_cache_json() const {
    return json{
        {"content", content},
        {"model", model},
        {"finish_reason", finish_reason},
        {"tool_calls", tool_calls},
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"reasoning_tokens", reasoning_tokens},
        {"cached_tokens", cached_tokens},
        {"billing_source", billing_source},
        {"cost", cost},
        {"allowance_usd", allowance_usd},
        {"latency_ms", latency_ms},
        {"raw_usage", raw_usage},
    };
}

LLMResponse LLMResponse::from_cache_json(const json & d) {
    LLMResponse r;
    r.content = d.value("content", std::string(""));
    r.model = text_or(field(d, "model"), "");
    r.finish_reason = text_or(field(d, "finish_reason"), "stop");
    if (field(d, "tool_calls").is_array()) r.tool_calls = field(d, "tool_calls");
    r.prompt_tokens = count_or_zero(field(d, "prompt_tokens"));
    r.completion_tokens = count_or_zero(field(d, "completion_tokens"));
    r.reasoning_tokens = count_or_zero(field(d, "reasoning_tokens"));
    r.cached_tokens = count_or_zero(field(d, "cached_tokens"));
    r.billing_source = text_or(field(d, "billing_source"), "");
    r.cost = number_or(field(d, "cost"), 0.0);
    r.allowance_usd = number_or(field(d, "allowance_usd"), 0.0);
    r.latency_ms = number_or(field(d, "latency_ms"), 0.0);
    r.from_cache = true;
    if (field(d, "raw_usage").is_object()) r.raw_usage = field(d, "raw_usage");
    return r;
}

std::optional<json> extract_json_object(const std::string & text) {
    std::string s = text;
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) s.pop_back();
    if (s.empty()) return std::nullopt;
    try {
        json obj = json::parse(s);
        if (obj.is_object()) return obj;
    } catch (...) {}
    auto lo = s.find('{');
    auto hi = s.rfind('}');
    if (lo != std::string::npos && hi != std::string::npos && hi > lo) {
        try {
            json obj = json::parse(s.substr(lo, hi - lo + 1));
            if (obj.is_object()) return obj;
        } catch (...) {}
    }
    return std::nullopt;
}

GoBillingInfo verify_go_billing(const json & usage) {
    if (!field(usage, "opencode").is_object()) {
        throw BillingViolationError("missing usage.opencode metadata: " + usage.dump());
    }
    const GoBillingInfo info = read_go_billing(usage);
    if (!is_go_source(info.billing_source) || info.cost != 0.0) {
        throw BillingViolationError(
            "OpenCode Go circuit breaker tripped: billing_source='" + info.billing_source +
            "', cost=" + std::to_string(info.cost)
        );
    }
    return info;
}

std::string llm_cache_key(const json & payload) {
    // nlohmann::json::dump() sorts object keys lexicographically, uses compact separators ("," and ":"),
    // preserves raw UTF-8 (ensure_ascii=False), and formats double 0.0 as "0.0" — matching Python json.dumps!
    std::string blob = payload.dump(-1, ' ', false, json::error_handler_t::replace);
    return sha256_text(blob);
}

// ================================================================ LLMClient
LLMClient::LLMClient(const LLMConfig & cfg, OverrideFn override_fn)
    : cfg_(cfg), override_fn_(std::move(override_fn)) {
    base_url_ = cfg_.base_url;
    while (!base_url_.empty() && base_url_.back() == '/') base_url_.pop_back();
    chat_url_ = ends_with(base_url_, "/chat/completions") ? base_url_ : (base_url_ + "/chat/completions");

    if (cfg_.enforce_go_billing) {
        std::string prefix = std::string(kOpenCodeGoBase) + "/";
        if (!starts_with(chat_url_, prefix)) {
            throw BillingViolationError("refusing non-Go chat endpoint: " + chat_url_);
        }
        if (!cfg_.usage_url.empty() && !starts_with(cfg_.usage_url, prefix)) {
            throw BillingViolationError("refusing non-Go usage endpoint: " + cfg_.usage_url);
        }
    }
    if (!override_fn_) {  // a mistake in the configuration has to show now, not at each request
        check_header("Authorization", configured_api_key().value_or(""));
        check_header("User-Agent", cfg_.user_agent);
        for (const auto & kv : cfg_.extra_headers) check_header(kv.first, kv.second);
        if (cfg_.enforce_go_billing) check_header(kSessionHeader, cfg_.default_session_id);
    }
}

std::optional<std::string> LLMClient::configured_api_key() const {
    const std::string key = trim(cfg_.api_key);
    if (!key.empty()) return key;
    if (const char * v = std::getenv(cfg_.api_key_env.c_str())) return trim(v);
    return std::nullopt;
}

std::string LLMClient::resolve_api_key() const {
    if (const auto key = configured_api_key()) return *key;
    const auto & keys = dotenv_keys();
    const auto it = keys.find(cfg_.api_key_env);
    return it == keys.end() ? "" : it->second;
}

std::string LLMClient::cache_file_path(const std::string & model, const std::string & key) const {
    if (cfg_.cache_dir.empty()) return "";
    std::string safe_m = model;
    for (char & c : safe_m) if (c == '/' || c == ':') c = '_';
    const std::string name = sha256_text(chat_url_ + "\n" + key);  // two servers may answer the same request differently
    return (std::filesystem::path(cfg_.cache_dir) / safe_m / name.substr(0, 2) / (name + ".json")).string();
}

void LLMClient::write_cache(const std::string & file, const LLMResponse & resp) {
    namespace fs = std::filesystem;
    static std::atomic<uint64_t> n_files{std::random_device{}()};  // other threads and processes write here too
    const fs::path path(file);
    fs::path tmp = path;
    tmp += "." + std::to_string(std::random_device{}()) + "-" + std::to_string(n_files.fetch_add(1)) + ".tmp";
    try {
        fs::create_directories(path.parent_path());
        std::ofstream ofs(tmp, std::ios::trunc);
        ofs << resp.to_cache_json().dump(-1, ' ', false, json::error_handler_t::replace);
        ofs.close();
        if (!ofs) throw std::runtime_error("cannot write " + tmp.string());
        atomic_replace_file(tmp, path);
    } catch (const std::exception &) {
        // The reply is paid for and good: a full disk or a read-only folder must not lose it.
        std::error_code ec;
        fs::remove(tmp, ec);
        std::lock_guard<std::mutex> lk(mu_);
        n_cache_write_errors_ += 1;
    }
}

json LLMClient::build_payload(const json & messages, const ChatRequestOptions & opts) const {
    const std::string m = opts.model.empty() ? cfg_.model : opts.model;
    json payload = {
        {"model", m},
        {"messages", messages},
        {"max_tokens", static_cast<int64_t>(opts.max_tokens)},
        {"temperature", static_cast<double>(opts.temperature)},
    };
    const auto eff = opts.reasoning_effort.has_value() ? opts.reasoning_effort : cfg_.reasoning_effort;
    if (eff.has_value() && !eff->empty()) {
        payload["reasoning_effort"] = *eff;
    }
    if (opts.response_format.has_value()) {
        payload["response_format"] = *opts.response_format;
    }
    if (opts.tools.has_value()) {
        payload["tools"] = *opts.tools;
    }
    if (opts.tool_choice.has_value()) {
        payload["tool_choice"] = *opts.tool_choice;
    }
    return payload;
}

std::vector<std::string> LLMClient::build_headers(const std::string & session_id) const {
    std::vector<std::string> lines;
    const auto add = [&lines](const std::string & name, const std::string & value) {
        check_header(name, value);
        lines.push_back(name + ": " + value);
    };
    add("Content-Type", "application/json");
    add("User-Agent", cfg_.user_agent);
    const std::string key = resolve_api_key();
    if (!key.empty()) add("Authorization", "Bearer " + key);
    for (const auto & kv : cfg_.extra_headers) add(kv.first, kv.second);
    const std::string sid = session_id.empty() ? cfg_.default_session_id : session_id;
    if (!sid.empty() && cfg_.enforce_go_billing) add(kSessionHeader, sid);
    return lines;
}

double LLMClient::reserve_slot() {
    std::lock_guard<std::mutex> lk(mu_);
    const double now_s = monotonic_sec();
    const double start = std::max(now_s, next_slot_s_);
    next_slot_s_ = start + std::max(0.0, cfg_.min_interval_s);
    return start - now_s;
}

void LLMClient::request(
    const std::string & url, const json * payload, const std::string & session_id, ReplyReader & reader
) {
    const std::string body = payload ? payload->dump(-1, ' ', false, json::error_handler_t::replace) : "";
    const HttpRequest req{url, payload ? &body : nullptr, build_headers(session_id), cfg_.user_agent, cfg_.timeout_s};
    CancelToken never;
    CancelToken & token = t_cancel ? *t_cancel : never;
    const auto stop = [&url]() { return RequestCancelledError("request to " + url + " was cancelled"); };

    for (int32_t attempt = 0;; ++attempt) {
        if (!token.wait_for(reserve_slot())) throw stop();
        reader.reset();
        const HttpResult res = http_send(req, token, reader);
        if (reader.failure) std::rethrow_exception(reader.failure);

        std::string error;
        bool can_retry = true;
        if (!reader.error.empty()) {
            error = "bad reply from " + url + ": " + excerpt(reader.error, 500);
        } else if (!res.error.empty() && !reader.done) {
            error = "request error for " + url + ": " + res.error;
            // Someone waits for a stream, so a silent server is not given the same time again.
            can_retry = !(reader.stream && res.error == kTimeoutError);
        } else if (res.status < 200 || res.status >= 300) {
            error = "HTTP " + std::to_string(res.status) + " from " + url + ": " + excerpt(reader.body, 500);
            can_retry = is_transient(res.status);
        } else {
            const std::string flaw = reader.finish();
            if (flaw.empty()) return;
            error = "bad reply from " + url + ": " + excerpt(flaw, 500);
        }
        if (token.cancelled()) throw stop();
        // Text that the caller has already seen cannot be taken back, and a paid reply must be counted.
        if (!can_retry || reader.is_paid() || attempt >= cfg_.max_retries) throw LLMRequestError(error);
        if (!token.wait_for(retry_delay_s(attempt, res.retry_after))) throw stop();
    }
}

void LLMClient::record_audit(const LLMResponse & resp, const std::string & session_id, const std::string & tag) const {
    if (cfg_.audit_path.empty()) return;
    json row = {
        {"ts", now_str()},
        {"tag", tag},
        {"model", resp.model},
        {"session_id", session_id},
        {"from_cache", resp.from_cache},
        {"latency_ms", py_round(resp.latency_ms, 1)},
        {"finish_reason", resp.finish_reason},
        {"prompt_tokens", resp.prompt_tokens},
        {"completion_tokens", resp.completion_tokens},
        {"reasoning_tokens", resp.reasoning_tokens},
        {"cached_tokens", resp.cached_tokens},
        {"billing_source", resp.billing_source},
        {"cost", resp.cost},
        {"allowance_usd", py_round(resp.allowance_usd, 6)},
    };
    try {
        std::lock_guard<std::mutex> lk(audit_mu_);
        std::filesystem::path p(cfg_.audit_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::app);
        ofs << row.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
    } catch (...) {}
}

void LLMClient::record(const LLMResponse & resp, const std::string & session_id, const std::string & tag) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (resp.from_cache) {
            n_cache_hits_ += 1;
        } else {
            n_live_calls_ += 1;
            total_prompt_tokens_ += resp.prompt_tokens;
            total_completion_tokens_ += resp.completion_tokens;
            total_reasoning_tokens_ += resp.reasoning_tokens;
            total_cached_tokens_ += resp.cached_tokens;
            total_allowance_usd_ += resp.allowance_usd;
            total_cost_usd_ += resp.cost;
            live_latencies_ms_.push_back(resp.latency_ms);
        }
    }
    record_audit(resp, session_id, tag);
}

std::string LLMClient::find_billing_violation(const json & usage) {
    if (!cfg_.enforce_go_billing) return "";
    try {
        verify_go_billing(usage);
        return "";
    } catch (const BillingViolationError & e) {
        // Missing fields are no sign of a charge: they fail this call, but the next reply may have them.
        if (names_charge(usage)) {
            std::lock_guard<std::mutex> lk(mu_);
            if (billing_violation_.empty()) billing_violation_ = e.what();
        }
        return e.what();
    }
}

LLMResponse LLMClient::run(const json & messages, const ChatRequestOptions & opts, const CallMode & mode) {
    const std::string model = opts.model.empty() ? cfg_.model : opts.model;
    const std::string sid = opts.session_id.empty() ? cfg_.default_session_id : opts.session_id;
    json payload = build_payload(messages, opts);
    const std::string key = llm_cache_key(payload);

    // Hands a reply that is there at once to a stream's callback, as one piece.
    const auto show = [&mode](const LLMResponse & resp) {
        if (mode.on_delta && *mode.on_delta && !resp.content.empty()) (*mode.on_delta)(resp.content);
    };
    const auto deliver = [&](LLMResponse resp) {
        record(resp, sid, opts.tag);
        show(resp);
        return resp;
    };
    OverrideFn ov;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ov = override_fn_;
    }
    if (ov) {
        if (t_cancel && t_cancel->cancelled()) throw RequestCancelledError("request was cancelled");
        if (auto got = ov(payload, key, opts.tag)) return deliver(std::move(*got));
    }
    const std::string cfile = opts.use_cache.value_or(cfg_.use_cache) ? cache_file_path(model, key) : "";
    if (!cfile.empty()) {
        if (auto hit = read_cache(cfile); hit && is_cacheable(*hit, mode.schema)) return deliver(std::move(*hit));
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!billing_violation_.empty()) {
            throw BillingViolationError(
                "no request was sent, because an earlier reply broke the billing rule (" + billing_violation_ +
                "); check the plan, then create a new client");
        }
    }

    if (mode.stream) {
        payload["stream"] = true;
        payload["stream_options"] = json{{"include_usage", true}};
    }
    ReplyReader reader(mode.stream, mode.on_delta, cfg_.enforce_go_billing);
    const double t0 = monotonic_sec();
    // Counts the call before anything can reject the reply: it is paid for either way.
    const auto received = [&]() {
        LLMResponse resp = reader.response(model, cfg_.enforce_go_billing);
        resp.latency_ms = (monotonic_sec() - t0) * 1000.0;
        record(resp, sid, opts.tag);
        return resp;
    };
    try {
        request(chat_url_, &payload, sid, reader);
    } catch (...) {
        if (reader.is_paid()) find_billing_violation(received().raw_usage);
        throw;  // what went wrong first is the error to report
    }
    const bool has_choice = !reader.is_whole() || first_choice(reader.reply).is_object();
    const bool has_usage = !field(reader.reply, "usage").empty();
    LLMResponse resp;
    if (has_choice || has_usage) {
        resp = received();
        const std::string violation = find_billing_violation(resp.raw_usage);
        if (!violation.empty()) throw BillingViolationError(violation);
    }
    if (!has_choice) {
        const std::string raw = reader.reply.dump(-1, ' ', false, json::error_handler_t::replace);
        throw LLMRequestError("empty choices in LLM response: " + excerpt(raw, 400));
    }
    if (reader.is_whole()) show(resp);
    if (!cfile.empty() && is_cacheable(resp, mode.schema)) write_cache(cfile, resp);
    return resp;
}

LLMResponse LLMClient::chat(const json & messages, const ChatRequestOptions & opts) {
    return run(messages, opts, CallMode{});
}

LLMResponse LLMClient::chat_stream(const json & messages, const StreamDeltaFn & on_delta, const ChatRequestOptions & opts) {
    CallMode mode;
    mode.stream = true;
    mode.on_delta = &on_delta;
    return run(messages, opts, mode);
}

namespace {

// Compact example of a JSON schema for the prompt, e.g. {"ops":[{"op":"ADD|NOOP","target_ids":[0],"fact":"..."}]}.
// Fields follow the order of "required" (a json object sorts its keys), because models write them in the order shown:
// the decision has to come before the text that depends on it.
std::string schema_shape(const json & schema) {
    if (!schema.is_object()) return "";
    if (schema.contains("enum") && schema["enum"].is_array()) {
        std::string alts;
        for (const auto & e : schema["enum"]) {
            if (!alts.empty()) alts += '|';
            alts += e.is_string() ? e.get<std::string>() : e.dump();
        }
        return json(alts).dump();
    }
    const std::string type = (schema.contains("type") && schema["type"].is_string()) ? schema["type"].get<std::string>() : "";
    if (type == "object" && schema.contains("properties") && schema["properties"].is_object()) {
        const json & props = schema["properties"];
        std::vector<std::string> keys;
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto & k : schema["required"]) {
                if (k.is_string() && props.contains(k.get<std::string>())) keys.push_back(k.get<std::string>());
            }
        }
        for (const auto & [key, sub] : props.items()) {
            if (std::find(keys.begin(), keys.end(), key) == keys.end()) keys.push_back(key);
        }
        std::string out;
        for (const auto & key : keys) {
            if (!out.empty()) out += ',';
            out += json(key).dump() + ":" + schema_shape(props[key]);
        }
        return "{" + out + "}";
    }
    if (type == "array") return "[" + (schema.contains("items") ? schema_shape(schema["items"]) : std::string()) + "]";
    if (type == "integer" || type == "number") return "0";
    if (type == "boolean") return "false";
    if (type == "string") return "\"...\"";
    return type.empty() ? "" : "null";
}

}  // namespace

std::pair<std::optional<json>, LLMResponse> LLMClient::chat_json(
    const json & messages,
    const std::string & schema_name,
    const json & schema,
    const ChatRequestOptions & opts
) {
    std::string mode = to_lower_utf8(cfg_.json_schema_mode.empty() ? "strict" : cfg_.json_schema_mode);
    ChatRequestOptions req_opts = opts;
    json req_msgs = messages;
    if (mode == "strict") {
        req_opts.response_format = json{
            {"type", "json_schema"},
            {"json_schema", {{"name", schema_name}, {"strict", true}, {"schema", schema}}},
        };
    } else {
        if (mode == "json_object") {
            req_opts.response_format = json{{"type", "json_object"}};
        } else {
            req_opts.response_format = std::nullopt;
        }
        // The API does not get the schema in these modes, so the prompt must ask for JSON (json_object APIs answer HTTP 400
        // if it never says "json") and name the fields, or models leave some out.
        if (req_msgs.is_array() && !req_msgs.empty() && req_msgs.back().is_object()) {
            const std::string shape = schema_shape(schema);
            std::string prev = req_msgs.back().value("content", std::string(""));
            req_msgs.back()["content"] = prev + "\n\nRespond ONLY with a valid JSON object." +
                (shape.empty() ? std::string() : " Give every field shown in this shape: " + shape);
        }
    }

    CallMode call;
    call.schema = &schema;
    LLMResponse resp = run(req_msgs, req_opts, call);
    std::string trimmed = clean_text(resp.content);
    if (resp.finish_reason == "length" || trimmed.empty()) {
        return {std::nullopt, std::move(resp)};
    }
    return {extract_json_object(resp.content), std::move(resp)};
}

json LLMClient::get_usage() {
    if (cfg_.usage_url.empty()) {
        return json{{"stats", stats_json()}};
    }
    ReplyReader reader;
    request(cfg_.usage_url, nullptr, "", reader);
    return reader.reply;
}

json LLMClient::stats_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    json lat = {{"n", 0}};
    if (!live_latencies_ms_.empty()) {
        auto v = live_latencies_ms_;
        std::sort(v.begin(), v.end());
        auto pct = [&](double q) {
            double k = static_cast<double>(v.size() - 1) * q;
            size_t lo = static_cast<size_t>(k);
            size_t hi = std::min(lo + 1, v.size() - 1);
            return v[lo] + (v[hi] - v[lo]) * (k - static_cast<double>(lo));
        };
        double sum = 0.0;
        for (double x : v) sum += x;
        lat = {
            {"n", v.size()},
            {"mean", py_round(sum / static_cast<double>(v.size()), 1)},
            {"p50", py_round(pct(0.5), 1)},
            {"p95", py_round(pct(0.95), 1)},
            {"min", py_round(v.front(), 1)},
            {"max", py_round(v.back(), 1)},
        };
    }
    return json{
        {"base_url", base_url_},
        {"model", cfg_.model},
        {"n_live_calls", n_live_calls_},
        {"n_cache_hits", n_cache_hits_},
        {"n_cache_write_errors", n_cache_write_errors_},
        {"total_prompt_tokens", total_prompt_tokens_},
        {"total_completion_tokens", total_completion_tokens_},
        {"total_reasoning_tokens", total_reasoning_tokens_},
        {"total_cached_tokens", total_cached_tokens_},
        {"total_allowance_usd", py_round(total_allowance_usd_, 6)},
        {"total_cost_usd", py_round(total_cost_usd_, 6)},
        {"live_latency_ms", lat},
    };
}

}  // namespace mk
