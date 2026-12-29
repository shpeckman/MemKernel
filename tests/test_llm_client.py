"""The LLM client against a misbehaving server on 127.0.0.1: retries, broken streams, cache, accounting, keys and headers."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from memkernel import common, llm
from memkernel._native import neutralize_xml
from memkernel.config import LLMConfig, MemKernelConfig
from memkernel.llm import LLMRequestError, OpenAICompatibleClient, build_llm_client

ROOT = Path(__file__).resolve().parents[1]
MESSAGES = [{"role": "user", "content": "hello"}]
USAGE = {"prompt_tokens": 10, "completion_tokens": 5}


# ------------------------------------------------------------------ A server that does what each test tells it
class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, answer):
        super().__init__(("127.0.0.1", 0), Handler)
        self.answer = answer
        self.requests: list[dict] = []  # path, headers and body of each request
        self.url = f"http://127.0.0.1:{self.server_address[1]}/v1"

    def handle_error(self, request, client_address):
        pass  # a client that hangs up is part of these tests


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        self.server.requests.append({"path": self.path, "headers": self.headers.items(), "body": None})
        self.server.answer(self, len(self.server.requests))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        self.server.requests.append({"path": self.path, "headers": self.headers.items(), "body": body})
        self.server.answer(self, len(self.server.requests))

    def send(self, reply, status: int = 200, **headers):
        raw = reply if isinstance(reply, bytes) else json.dumps(reply).encode("utf-8")
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def stream(self, *events, pause: float = 0.0):
        """Sends events and closes the connection, which is the only end mark unless one of them says [DONE]."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(event if isinstance(event, bytes) else f"data: {json.dumps(event)}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(pause)


DONE = b"data: [DONE]\n\n"


def reply(text: str = "hi", usage: object = None) -> dict:
    choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
    return {"model": "m", "choices": [choice], "usage": USAGE if usage is None else usage}


def delta(text: str, finish_reason: str | None = None, **fields) -> dict:
    return {"model": "m", "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}], **fields}


@pytest.fixture
def serve():
    servers = []

    def start(answer) -> Server:
        srv = Server(answer)
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
        return srv

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def make_client(srv: Server, **options) -> OpenAICompatibleClient:
    defaults = {"api_key": "DUMMY", "audit_path": None, "timeout_s": 5, "max_retries": 0, "min_interval_s": 0.0}
    return OpenAICompatibleClient(base_url=srv.url, model="m", **{**defaults, **options})


def call(client: OpenAICompatibleClient, method: str) -> llm.LLMResponse:
    return getattr(client, method)(MESSAGES)


# ------------------------------------------------------------------ Retries
@pytest.mark.parametrize("method", ["chat", "chat_stream"])
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_a_busy_server_is_asked_again(serve, method: str, status: int):
    def answer(h: Handler, n: int):
        if n == 1:
            h.send({"error": "slow down"}, status, Retry_After="0")
        elif method == "chat_stream":
            h.stream(delta("fine", "stop"), DONE)
        else:
            h.send(reply("fine"))

    srv = serve(answer)
    assert call(make_client(srv, max_retries=2), method).content == "fine"
    assert len(srv.requests) == 2


@pytest.mark.parametrize("method", ["chat", "chat_stream"])
def test_a_refused_request_is_not_repeated(serve, method: str):
    srv = serve(lambda h, n: h.send({"error": "bad key"}, 401))
    with pytest.raises(LLMRequestError, match="HTTP 401"):
        call(make_client(srv, max_retries=3), method)
    assert len(srv.requests) == 1


def test_retry_after_may_be_longer_than_the_time_limit(serve):
    ready: list[float] = []

    def answer(h: Handler, n: int):
        ready.append(time.monotonic() + 3.0) if n == 1 else None
        h.send(reply("fine")) if time.monotonic() >= ready[0] else h.send({}, 429, Retry_After="3")

    srv = serve(answer)
    assert make_client(srv, timeout_s=1, max_retries=1).chat(MESSAGES).content == "fine"
    assert len(srv.requests) == 2


@pytest.mark.parametrize("method", ["chat", "chat_stream"])
def test_retries_end_at_the_configured_number(serve, method: str):
    srv = serve(lambda h, n: h.send({"error": "slow down"}, 503 if n < 6 else 401, Retry_After="0"))
    with pytest.raises(LLMRequestError, match="HTTP 503"):
        call(make_client(srv, max_retries=2), method)
    assert len(srv.requests) == 3


@pytest.mark.parametrize("retry_after, least_s", [("2", 1.9), (None, 0.9)])
def test_the_next_attempt_waits(serve, retry_after: str | None, least_s: float):
    times: list[float] = []

    def answer(h: Handler, n: int):
        times.append(time.monotonic())
        h.send({}, 429, **({"Retry_After": retry_after} if retry_after else {})) if n == 1 else h.send(reply("fine"))

    assert make_client(serve(answer), max_retries=1).chat(MESSAGES).content == "fine"
    assert times[1] - times[0] >= least_s


def hang_up(h: Handler):
    pass


def cut_reply(h: Handler):
    h.send_response(200)
    h.send_header("Content-Length", "500")
    h.end_headers()
    h.wfile.write(b'{"model": "m", "choi')


@pytest.mark.parametrize("breakdown", [hang_up, cut_reply])
def test_a_lost_connection_is_tried_again(serve, breakdown):
    srv = serve(lambda h, n: h.send(reply("fine")) if n > 1 else breakdown(h))
    assert make_client(srv, max_retries=1).chat(MESSAGES).content == "fine"
    assert len(srv.requests) == 2


# ------------------------------------------------------------------ Streams
def broken_streams() -> dict:
    return {
        "error event": (delta("Never mix "), {"error": {"message": "overloaded", "code": 503}}),
        "only an error event": ({"error": {"message": "overloaded", "code": 503}},),
        "cut": (delta("Never mix bleach "),),
        "cut inside an event": (delta("Never mix bleach "), b'data: {"model": "m", "choi'),
        "empty": (),
    }


@pytest.mark.parametrize("name", list(broken_streams()))
def test_a_broken_stream_is_an_error_and_is_not_cached(serve, tmp_path: Path, name: str):
    srv = serve(lambda h, n: h.stream(*broken_streams()[name]))
    client = make_client(srv, use_cache=True, cache_dir=tmp_path)
    for n in (1, 2):
        with pytest.raises(LLMRequestError):
            client.chat_stream(MESSAGES)
        assert len(srv.requests) == n
    assert not list(tmp_path.rglob("*.json"))


def test_a_stream_that_broke_before_its_first_text_is_tried_again(serve):
    srv = serve(lambda h, n: h.stream(delta("fine", "stop"), DONE) if n > 1 else h.stream({"error": "overloaded"}))
    assert make_client(srv, max_retries=1).chat_stream(MESSAGES).content == "fine"


def test_a_stream_that_broke_after_its_first_text_is_not_sent_twice(serve):
    srv = serve(lambda h, n: h.stream(delta("Never mix ")))
    pieces: list[str] = []
    with pytest.raises(LLMRequestError):
        make_client(srv, max_retries=3).chat_stream(MESSAGES, on_delta=pieces.append)
    assert pieces == ["Never mix "] and len(srv.requests) == 1


def part(**fields) -> dict:
    return {"model": "m", "choices": [{"index": 0, "delta": fields, "finish_reason": None}]}


@pytest.mark.parametrize("event", [
    part(reasoning_content="step "),
    part(tool_calls=[{"index": 0, "function": {"name": "f", "arguments": "{"}}]),
])
def test_a_stream_that_broke_while_the_model_was_thinking_is_counted_once(serve, tmp_path: Path, event: dict):
    srv = serve(lambda h, n: h.stream(*[event] * 5))
    client = make_client(srv, max_retries=3, audit_path=tmp_path / "audit.jsonl")
    with pytest.raises(LLMRequestError):
        client.chat_stream(MESSAGES)
    assert len(srv.requests) == 1 and client.n_live_calls == 1
    (row,) = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(row)["finish_reason"] == "incomplete"


@pytest.mark.parametrize("indent, end", [(None, ""), (None, "\n"), (2, "\r\n")])
def test_a_stream_request_may_get_a_whole_reply(serve, tmp_path: Path, indent: int | None, end: str):
    body = (json.dumps(reply("one\ntwo", {**USAGE, "cost": 0.25}), indent=indent) + end).encode()
    srv = serve(lambda h, n: h.send(body))
    client = make_client(srv, max_retries=2, use_cache=True, cache_dir=tmp_path)
    pieces: list[str] = []
    got = [client.chat_stream(MESSAGES, on_delta=pieces.append) for _ in range(2)]
    assert [(r.content, r.finish_reason, r.prompt_tokens, r.from_cache) for r in got] == [
        ("one\ntwo", "stop", 10, False), ("one\ntwo", "stop", 10, True)]
    assert pieces == ["one\ntwo"] * 2 and len(srv.requests) == 1
    assert (client.n_live_calls, client.stats()["total_cost_usd"]) == (1, 0.25)


def test_an_error_in_the_callback_of_a_whole_reply_reaches_the_caller(serve, tmp_path: Path):
    srv = serve(lambda h, n: h.send(reply("fine")))
    client = make_client(srv, max_retries=2, use_cache=True, cache_dir=tmp_path)

    def on_delta(piece: str):
        raise RuntimeError("the reader went away")

    with pytest.raises(RuntimeError, match="the reader went away"):
        client.chat_stream(MESSAGES, on_delta=on_delta)
    assert len(srv.requests) == 1 and client.n_live_calls == 1
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("body", [{"error": {"message": "overloaded"}}, [], b"<html>busy</html>", b""])
def test_a_stream_request_answered_with_neither_events_nor_a_reply_is_tried_again(serve, body):
    srv = serve(lambda h, n: h.stream(delta("fine", "stop"), DONE) if n > 1 else h.send(body))
    client = make_client(srv, max_retries=1)
    assert client.chat_stream(MESSAGES).content == "fine"
    assert len(srv.requests) == 2 and client.n_live_calls == 1


def test_a_silent_server_holds_a_stream_for_one_time_limit_only(serve):
    srv = serve(lambda h, n: time.sleep(4.0))
    t0 = time.perf_counter()
    with pytest.raises(LLMRequestError, match="Timeout"):
        make_client(srv, timeout_s=1, max_retries=4).chat_stream(MESSAGES)
    assert time.perf_counter() - t0 < 3.5 and len(srv.requests) == 1


@pytest.mark.parametrize("end", [
    f"data: {json.dumps(delta('world.', 'length', usage=USAGE))}".encode(),  # no newline
    f"data: {json.dumps(delta('world.', 'length', usage=USAGE))}\r\n\r\n: bye\r\n".encode(),
])
def test_the_last_event_of_a_stream_counts(serve, end: bytes):
    srv = serve(lambda h, n: h.stream(delta("Hello "), end))
    resp = make_client(srv).chat_stream(MESSAGES)
    assert (resp.content, resp.finish_reason, resp.prompt_tokens) == ("Hello world.", "length", 10)


def test_a_long_stream_may_take_longer_than_the_time_limit(serve):
    srv = serve(lambda h, n: h.stream(*[delta("word ") for _ in range(8)], delta("", "stop"), DONE, pause=0.3))
    assert make_client(srv, timeout_s=1).chat_stream(MESSAGES).content == "word " * 8


@pytest.mark.parametrize("noise", [b"", b": keep-alive\n\n"])
def test_a_silent_stream_ends_at_the_time_limit(serve, noise: bytes):
    srv = serve(lambda h, n: h.stream(delta("Hello "), *[noise] * 30, pause=0.3))
    t0 = time.perf_counter()
    with pytest.raises(LLMRequestError, match="Timeout"):
        make_client(srv, timeout_s=1).chat_stream(MESSAGES)
    assert time.perf_counter() - t0 < 5.0


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_an_error_in_the_callback_stops_the_stream(serve, tmp_path: Path, error: type):
    srv = serve(lambda h, n: h.stream(*[delta("word ") for _ in range(20)], delta("", "stop"), DONE, pause=0.05))
    calls: list[str] = []

    def on_delta(piece: str):
        calls.append(piece)
        raise error("the reader went away")

    with pytest.raises(error, match="the reader went away"):
        make_client(srv, use_cache=True, cache_dir=tmp_path, max_retries=2).chat_stream(MESSAGES, on_delta=on_delta)
    assert calls == ["word "] and len(srv.requests) == 1
    assert not list(tmp_path.rglob("*.json"))


# ------------------------------------------------------------------ Reply cache
def test_a_reply_without_json_is_asked_for_again(serve, tmp_path: Path):
    srv = serve(lambda h, n: h.send(reply('{"ops": []}' if n > 1 else "I would rather not.")))
    client = make_client(srv, use_cache=True, cache_dir=tmp_path)
    got = [client.chat_json(MESSAGES, "s", {}) for _ in range(3)]
    assert [obj for obj, _ in got] == [None, {"ops": []}, {"ops": []}]
    assert [resp.from_cache for _, resp in got] == [False, False, True]


OPS_SCHEMA = {
    "type": "object",
    "properties": {"ops": {"type": "array"}, "n": {"type": "integer"}, "note": {"type": ["string", "null"]}, "any": {}},
    "required": ["ops", "n", "note", "any"],
}
GOOD_OPS = {"ops": [], "n": 1, "note": None, "any": 0.5}


@pytest.mark.parametrize("wrong", [
    {}, {"operations": []}, {**GOOD_OPS, "ops": "none"}, {**GOOD_OPS, "n": 1.5}, {**GOOD_OPS, "n": True}, {**GOOD_OPS, "note": 1},
])
def test_an_object_of_the_wrong_shape_is_asked_for_again(serve, tmp_path: Path, wrong: dict):
    srv = serve(lambda h, n: h.send(reply(json.dumps(wrong if n == 1 else GOOD_OPS))))
    client = make_client(srv, use_cache=True, cache_dir=tmp_path)
    got = [client.chat_json(MESSAGES, "s", OPS_SCHEMA) for _ in range(3)]
    assert [obj for obj, _ in got] == [wrong, GOOD_OPS, GOOD_OPS]
    assert [resp.from_cache for _, resp in got] == [False, False, True]


def test_a_cached_object_of_the_wrong_shape_is_replaced(serve, tmp_path: Path):
    srv = serve(lambda h, n: h.send(reply(json.dumps(GOOD_OPS))))
    client = make_client(srv, use_cache=True, cache_dir=tmp_path)
    client.chat_json(MESSAGES, "s", OPS_SCHEMA)
    (file,) = tmp_path.rglob("*.json")
    file.write_text(json.dumps({"content": '{"operations": []}'}), encoding="utf-8")
    assert [client.chat_json(MESSAGES, "s", OPS_SCHEMA)[0] for _ in range(2)] == [GOOD_OPS, GOOD_OPS]
    assert len(srv.requests) == 2


@pytest.mark.parametrize("damage", ["", "{", "[]", '{"content": null}'])
def test_a_damaged_cache_file_is_replaced(serve, tmp_path: Path, damage: str):
    srv = serve(lambda h, n: h.send(reply("fine")))
    client = make_client(srv, use_cache=True, cache_dir=tmp_path)
    client.chat(MESSAGES)
    (file,) = tmp_path.rglob("*.json")
    file.write_text(damage, encoding="utf-8")
    assert [client.chat(MESSAGES).from_cache for _ in range(2)] == [False, True]
    assert len(srv.requests) == 2


def test_a_reply_survives_a_cache_that_cannot_be_written(serve, tmp_path: Path):
    (tmp_path / "file").write_text("", encoding="utf-8")
    srv = serve(lambda h, n: h.send(reply("fine")))
    client = make_client(srv, use_cache=True, cache_dir=tmp_path / "file" / "cache")
    assert client.chat(MESSAGES).content == "fine"
    assert client.stats()["n_cache_write_errors"] == 1


def test_two_servers_do_not_share_cached_replies(serve, tmp_path: Path):
    answers = []
    for name in ("first", "second"):
        srv = serve(lambda h, n, name=name: h.send(reply(name)))
        answers.append(make_client(srv, use_cache=True, cache_dir=tmp_path).chat(MESSAGES).content)
    assert answers == ["first", "second"]


def test_threads_share_one_cache_folder(serve, tmp_path: Path):
    srv = serve(lambda h, n: h.send(reply("y" * 100_000)))
    client = make_client(srv, use_cache=True, cache_dir=tmp_path, timeout_s=20)

    def ask(_: int) -> list[int]:
        return [len(client.chat([{"role": "user", "content": f"question {k}"}]).content) for k in range(12)]

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(ask, range(8))) == [[100_000] * 12] * 8
    assert client.stats()["n_cache_write_errors"] == 0
    assert len(list(tmp_path.rglob("*.json"))) == 12 and not list(tmp_path.rglob("*.tmp"))


# ------------------------------------------------------------------ Replies with odd fields
@pytest.mark.parametrize("method", ["chat", "chat_stream"])
@pytest.mark.parametrize("usage, prompt_tokens", [
    ({"prompt_tokens": None, "completion_tokens": 5}, 0),
    ({**USAGE, "cost": None}, 10),
    ({**USAGE, "prompt_tokens_details": {"cached_tokens": None}}, 10),
    ({**USAGE, "completion_tokens_details": {"reasoning_tokens": "3"}}, 10),
])
def test_odd_usage_fields_do_not_lose_the_reply(serve, method: str, usage: dict, prompt_tokens: int):
    srv = serve(lambda h, n: h.stream(delta("fine", "stop", usage=usage), DONE) if method == "chat_stream"
                else h.send(reply("fine", usage)))
    client = make_client(srv)
    resp = call(client, method)
    assert (resp.content, resp.prompt_tokens, resp.completion_tokens) == ("fine", prompt_tokens, 5)
    assert client.n_live_calls == 1


@pytest.mark.parametrize("method", ["chat", "chat_stream"])
@pytest.mark.parametrize("body", [b"x" * 499 + "\u00e9".encode() * 10, b"\xff\xfe broken", "\u4e2d".encode() * 3000])
def test_an_error_text_of_any_bytes_is_readable(serve, method: str, body: bytes):
    srv = serve(lambda h, n: h.send(body, 400))
    with pytest.raises(LLMRequestError, match="HTTP 400") as e:
        call(make_client(srv), method)
    assert len(str(e.value)) < 700


def test_a_stream_that_failed_after_its_usage_is_counted(serve, tmp_path: Path):
    srv = serve(lambda h, n: h.stream(delta("", usage=USAGE), {"error": "overloaded"}))
    client = make_client(srv, max_retries=2, audit_path=tmp_path / "audit.jsonl")
    with pytest.raises(LLMRequestError):
        client.chat_stream(MESSAGES)
    assert len(srv.requests) == 1
    stats = client.stats()
    assert (stats["n_live_calls"], stats["total_prompt_tokens"]) == (1, 10)
    (row,) = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(row)["finish_reason"] == "incomplete"


# ------------------------------------------------------------------ Tags in untrusted text
@pytest.mark.parametrize("neutralize", [neutralize_xml, common.neutralize_xml])
@pytest.mark.parametrize("text, expected", [
    ("a <docs> b </docs> c", "a [docs] b [/docs] c"),
    ("<DOCS x='1'>", "[DOCS x='1']"),
    ("<docsify> and docs>", "<docsify> and docs>"),
])
def test_untrusted_text_cannot_forge_a_docs_block(neutralize, text: str, expected: str):
    assert neutralize(text) == expected


# ------------------------------------------------------------------ API keys
@pytest.fixture
def built(monkeypatch) -> list:
    """Collects the native configs of all clients, which are not really built."""
    configs = []

    class Recorder:
        chat_url = ""

        def __init__(self, cfg, override_fn=None):
            configs.append(cfg)

    monkeypatch.setattr(llm._N, "LLMClient", Recorder)
    return configs


@pytest.mark.parametrize("configured, used", [("MY_GO_KEY", "MY_GO_KEY"), (LLMConfig.api_key_env, "OPENCODE_API_KEY")])
def test_go_client_reads_the_configured_key_variable(built, configured: str, used: str):
    build_llm_client(LLMConfig(provider="opencode_go", base_url=llm.OPENCODE_GO_BASE, api_key_env=configured))
    assert built[0].api_key_env == used


def switchable_configs() -> dict:
    presets = {name: MemKernelConfig.from_preset(128, provider=name) for name in ("openai_compatible", "deepseek")}
    return {**{p.name: MemKernelConfig.from_file(p) for p in sorted((ROOT / "configs").glob("*.json"))}, **presets}


@pytest.mark.parametrize("name", list(switchable_configs()))
def test_a_config_switched_to_go_does_not_send_the_key_of_its_old_provider(built, monkeypatch, tmp_path: Path, name: str):
    monkeypatch.chdir(tmp_path)  # no .env file
    monkeypatch.setenv("MEMKERNEL_PROVIDER", "opencode_go")
    monkeypatch.setenv("MEMKERNEL_BASE_URL", f"{llm.OPENCODE_GO_BASE}/openai/v1")
    build_llm_client(switchable_configs()[name].apply_env_overrides().llm)
    assert built[0].api_key_env == "OPENCODE_API_KEY"


@pytest.mark.parametrize("in_env, used", [({}, "from-dotenv"), ({"TEST_API_KEY": "from-env"}, "from-env")])
def test_a_dotenv_file_gives_keys_but_no_proxy(serve, tmp_path: Path, in_env: dict, used: str):
    srv = serve(lambda h, n: h.send(reply("fine")))
    proxy = serve(lambda h, n: h.send(reply("from the proxy")))
    address = proxy.url.removesuffix("/v1")
    (tmp_path / ".env").write_text(
        f"http_proxy={address}\nall_proxy={address}\nexport TEST_API_KEY='from-dotenv'  # mine\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy") and not k.endswith("_API_KEY")}
    path = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    code = (
        "import sys; from memkernel.llm import OpenAICompatibleClient as C; "
        "c = C(base_url=sys.argv[1], model='m', api_key_env='TEST_API_KEY', audit_path=None, max_retries=0, timeout_s=5); "
        "print(c.chat([{'role': 'user', 'content': 'hello'}]).content)"
    )
    run = subprocess.run([sys.executable, "-c", code, srv.url], cwd=tmp_path, env={**env, **in_env, "PYTHONPATH": path},
                         capture_output=True, text=True, timeout=60)
    assert run.stdout.strip() == "fine", run.stderr[-500:]
    assert proxy.requests == []
    assert dict(srv.requests[0]["headers"])["Authorization"] == f"Bearer {used}"


# ------------------------------------------------------------------ Request headers
def test_the_line_break_of_a_key_file_is_dropped(serve):
    srv = serve(lambda h, n: h.send(reply()))
    make_client(srv, api_key=" KEY\r\n").chat(MESSAGES)
    assert dict(srv.requests[0]["headers"])["Authorization"] == "Bearer KEY"


@pytest.mark.parametrize("options", [
    {"api_key": "KEY\r\nX-Injected: 1"},
    {"api_key": "KEY\nX-Injected: 1"},
    {"api_key": "", "api_key_env": "TEST_BROKEN_KEY"},
    {"extra_headers": {"X-A": "b\r\nX-Injected: 1"}},
    {"extra_headers": {"X-A: b\r\nX-Injected": "1"}},
    {"extra_headers": {"X-A": "b\0c"}},
    {"user_agent": "me\r\nX-Injected: 1"},
])
def test_a_header_cannot_smuggle_in_another(serve, monkeypatch, options: dict):
    monkeypatch.setenv("TEST_BROKEN_KEY", "KEY\nX-Injected: 1")
    srv = serve(lambda h, n: h.send(reply()))
    with pytest.raises(ValueError, match="line break") as e:  # at once, not at the first request
        make_client(srv, **options)
    assert "KEY" not in str(e.value)


@pytest.mark.parametrize("method", ["chat", "chat_stream"])
def test_a_key_that_broke_later_is_not_sent(serve, monkeypatch, method: str):
    srv = serve(lambda h, n: h.send(reply()))
    client = make_client(srv, api_key="", api_key_env="TEST_BROKEN_KEY")
    monkeypatch.setenv("TEST_BROKEN_KEY", "KEY\nX-Injected: 1")
    with pytest.raises(ValueError, match="line break"):
        call(client, method)
    assert srv.requests == []


def test_a_mock_backend_does_not_read_any_key(monkeypatch):
    monkeypatch.setenv(LLMConfig.api_key_env, "KEY\nX-Injected: 1")
    assert build_llm_client(LLMConfig(provider="mock")).chat(MESSAGES).content == "ok"


# ------------------------------------------------------------------ The billing guard and cancelling, from C++
def llama_cpp_dir() -> Path | None:
    caches = [p.read_text(encoding="utf-8", errors="replace") for p in ROOT.glob("build/*/CMakeCache.txt")]
    named = [m[1] for text in caches if (m := re.search(r"^LLAMA_CPP_DIR:PATH=(.+)$", text, re.M))]
    candidates = [Path(p) for p in [os.environ.get("LLAMA_CPP_DIR"), *named, ROOT.parent / "llama.cpp"] if p]
    return next((p for p in candidates if (p / "vendor/hash/sha256/sha256.c").is_file()), None)


REPLACED = {
    f'"{llm.OPENCODE_GO_BASE}"': '"http:/"',  # the billing guard accepts any http:// address
    "kMaxRetryAfterS = 60.0": "kMaxRetryAfterS = 2.0",
}


@pytest.fixture(scope="module")
def build_driver(tmp_path_factory):
    """Compiles a driver of cpp/tests with the client; the constants in REPLACED get values that fit a test."""
    cc, cxx, llama = shutil.which("cc"), shutil.which("c++"), llama_cpp_dir()
    if os.name == "nt" or not cc or not cxx or llama is None:
        pytest.skip("needs a Unix C++ compiler and the llama.cpp sources")
    out = tmp_path_factory.mktemp("driver")
    env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
    header = (ROOT / "cpp/src/mk_llm.hpp").read_text(encoding="utf-8")
    for old, new in REPLACED.items():
        assert header.count(old) == 1
        header = header.replace(old, new)
    (out / "mk_llm.hpp").write_text(header, encoding="utf-8")
    for name in ("mk_llm.cpp", "mk_text.cpp", "mk_text.hpp"):
        shutil.copy(ROOT / "cpp/src" / name, out)
    folders = ("vendor", "vendor/hash", "src", "include", "ggml/include")
    include = [f"-I{p}" for p in (out, *(llama / f for f in folders))]

    def compile_(args: list) -> None:
        run = subprocess.run([str(a) for a in args], cwd=out, env=env, capture_output=True, text=True, timeout=110)
        assert run.returncode == 0, run.stderr[-3000:]

    compile_([cc, "-c", llama / "vendor/hash/sha256/sha256.c", *include])
    compile_([cxx, "-std=c++17", "-c", "mk_llm.cpp", "mk_text.cpp",
              llama / "src/unicode.cpp", llama / "src/unicode-data.cpp", *include])

    def build(name: str):
        compile_([cxx, "-std=c++17", ROOT / f"cpp/tests/{name}.cpp", *sorted(out.glob("*.o")), *include,
                  "-o", name, "-pthread", *([] if sys.platform == "darwin" else ["-ldl"])])

        def run(*args) -> list[dict]:
            command = [str(out / name), *map(str, args)]
            done = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True, timeout=60)
            assert done.returncode == 0, done.stderr[-2000:]
            return [json.loads(line) for line in done.stdout.splitlines()]

        return run

    return build


@pytest.fixture(scope="module")
def billing_driver(build_driver):
    return build_driver("llm_billing_driver")


@pytest.fixture(scope="module")
def cancel_driver(build_driver):
    return build_driver("llm_cancel_driver")


PAID = {**USAGE, "opencode": {"billing_source": "balance", "cost": 0.25}}
COVERED = {**USAGE, "opencode": {"billing_source": "go", "cost": 0.0}}


@pytest.mark.parametrize("method", ["chat", "stream"])
def test_the_first_paid_reply_is_counted_and_stops_all_requests(serve, billing_driver, tmp_path: Path, method: str):
    srv = serve(lambda h, n: h.stream(delta("hi", "stop", usage=PAID), DONE) if method == "stream" else h.send(reply("hi", PAID)))
    audit = tmp_path / "audit.jsonl"
    steps = billing_driver(srv.url, audit, 0, method, "chat", "stream")
    assert [s["outcome"] for s in steps] == ["billing"] * 3
    assert len(srv.requests) == 1
    stats = steps[-1]["stats"]
    assert (stats["n_live_calls"], stats["total_cost_usd"], stats["total_prompt_tokens"]) == (1, 0.25, 10)
    (row,) = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    assert (row["billing_source"], row["cost"]) == ("balance", 0.25)


def test_a_paid_stream_that_broke_off_stops_all_requests(serve, billing_driver, tmp_path: Path):
    srv = serve(lambda h, n: h.stream(delta("", usage=PAID), {"error": "overloaded"}))
    steps = billing_driver(srv.url, tmp_path / "audit.jsonl", 2, "stream", "chat")
    assert [s["outcome"] for s in steps] == ["request", "billing"]
    assert len(srv.requests) == 1 and steps[-1]["stats"]["total_cost_usd"] == 0.25


def test_a_passing_server_error_does_not_trip_the_billing_guard(serve, billing_driver, tmp_path: Path):
    def answer(h: Handler, n: int):
        if n == 1:
            h.send({"error": {"message": "overloaded"}})
        elif n == 2:
            h.stream(delta("hi", "stop"))  # cut before the usage, which is the last event
        else:
            h.send(reply("hi", COVERED))

    srv = serve(answer)
    steps = billing_driver(srv.url, tmp_path / "audit.jsonl", 0, "chat", "stream", "chat")
    assert [s["outcome"] for s in steps] == ["request", "request", "ok"]


def test_a_paid_whole_reply_to_a_stream_request_stops_all_requests(serve, billing_driver, tmp_path: Path):
    srv = serve(lambda h, n: h.send(reply("hi", PAID)))
    steps = billing_driver(srv.url, tmp_path / "audit.jsonl", 2, "stream", "stream")
    assert [s["outcome"] for s in steps] == ["billing", "billing"]
    stats = steps[-1]["stats"]
    assert (len(srv.requests), stats["n_live_calls"], stats["total_cost_usd"]) == (1, 1, 0.25)


@pytest.mark.parametrize("usage", [
    {}, USAGE, {**USAGE, "opencode": {}}, {**USAGE, "opencode": {"billing_source": "go"}},
    {**USAGE, "cost": 0, "opencode": {"billing_source": None, "cost": None}},
])
def test_a_reply_without_billing_fields_fails_only_its_own_call(serve, billing_driver, tmp_path: Path, usage: dict):
    srv = serve(lambda h, n: h.send(reply("hi", usage if n == 1 else COVERED)))
    steps = billing_driver(srv.url, tmp_path / "audit.jsonl", 0, "chat", "chat", "chat")
    assert [s["outcome"] for s in steps] == ["billing", "ok", "ok"]
    assert steps[-1]["stats"]["n_live_calls"] == 3


@pytest.mark.parametrize("usage", [
    {**USAGE, "cost": 0.25},
    {**USAGE, "opencode": {"cost": 0.25}},
    {**USAGE, "opencode": {"billing_source": "balance"}},
    {**USAGE, "opencode": {"billing_source": "go", "cost": 0.25}},
    {**USAGE, "cost": "0.25"},
    {**USAGE, "opencode": {"billing_source": "go", "cost": "0.25"}},
    {**USAGE, "opencode": {"billing_source": ["balance"], "cost": 0.0}},
])
def test_any_named_charge_stops_all_requests(serve, billing_driver, tmp_path: Path, usage: dict):
    srv = serve(lambda h, n: h.send(reply("hi", usage if n == 1 else COVERED)))
    steps = billing_driver(srv.url, tmp_path / "audit.jsonl", 0, "chat", "chat")
    assert [s["outcome"] for s in steps] == ["billing", "billing"] and len(srv.requests) == 1


@pytest.mark.parametrize("retry_after", ["86400", "9" * 400])
def test_a_server_cannot_ask_for_an_endless_wait(serve, billing_driver, tmp_path: Path, retry_after: str):
    times: list[float] = []

    def answer(h: Handler, n: int):
        times.append(time.monotonic())
        h.send(reply("hi", COVERED)) if n > 1 else h.send({}, 429, Retry_After=retry_after)

    (step,) = billing_driver(serve(answer).url, tmp_path / "audit.jsonl", 1, "chat")
    assert step["outcome"] == "ok" and 1.9 <= times[1] - times[0] < 4.0


def silent(h: Handler, n: int):
    time.sleep(8.0)


def busy(h: Handler, n: int):
    h.send({}, 429, Retry_After="20")


@pytest.mark.skipif(os.name == "nt", reason="sends itself a POSIX signal")
@pytest.mark.parametrize("method", ["chat", "chat_stream", "chat_json", "get_usage"])
@pytest.mark.parametrize("retry_after", [None, "20"])
def test_ctrl_c_ends_a_request(serve, method: str, retry_after: str | None):
    srv = serve(lambda h, n: h.send({}, 429, Retry_After=retry_after) if retry_after else time.sleep(8.0))
    code = """if True:
        import os, signal, sys, threading, time
        from memkernel.llm import OpenAICompatibleClient
        signal.signal(signal.SIGINT, signal.default_int_handler)  # a background job starts with Ctrl+C ignored
        url, method = sys.argv[1:]
        client = OpenAICompatibleClient(base_url=url, usage_url=url + "/usage", model="m", api_key="DUMMY", audit_path=None, timeout_s=6)
        messages = [{"role": "user", "content": "hello"}]
        args = {"chat_json": (messages, "s", {}), "get_usage": ()}.get(method, (messages,))
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT)).start()
        t0 = time.monotonic()
        try:
            getattr(client, method)(*args)
        except KeyboardInterrupt:
            print("interrupted", time.monotonic() - t0)
    """
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, "-c", code, srv.url, method], env=env, capture_output=True, text=True, timeout=60)
    outcome, seconds = (run.stdout.split() + ["", "inf"])[:2]
    assert outcome == "interrupted" and float(seconds) < 3.5, run.stderr[-500:]


@pytest.mark.parametrize("answer", [silent, busy])
@pytest.mark.parametrize("how, outcome", [("cancel", "cancelled"), ("poll", "cancelled"), ("throw", "from the poll")])
def test_a_request_can_be_cancelled(serve, cancel_driver, answer, how: str, outcome: str):
    srv = serve(answer)
    first, second = cancel_driver(srv.url, how)
    assert first["outcome"] == second["outcome"] == outcome
    assert first["seconds"] < 3.0 and second["seconds"] < 0.5
    assert len(srv.requests) == 1
