"""Tests for the embeddings API client and for the caches and lazy loading of the local models."""
from __future__ import annotations

import gc
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

from memkernel import _native, embed
from memkernel.config import MemKernelConfig, RetrievalConfig, StoreConfig
from memkernel.embed import (
    CharTokenizer,
    HashEmbedder,
    LexReranker,
    LlamaCppEmbedder,
    LlamaCppReranker,
    OpenAIEmbeddingClient,
    build_retrieval_stack,
)
from memkernel.session import MemKernelSession
from memkernel.store import MemKernelStore

HASH = HashEmbedder()
HALF = 1e-3  # the caches keep half precision


def entries(texts: list[str]) -> list[dict]:
    return [{"index": i, "embedding": v.tolist()} for i, v in enumerate(HASH.full_docs(texts))]


@pytest.fixture
def server(monkeypatch):
    """An embeddings server. `replies` holds what it does next: (status, body or function of the texts, headers)."""
    state = types.SimpleNamespace(replies=[], requests=[])

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            state.requests.append(texts)
            status, body, headers = state.replies.pop(0) if state.replies else (200, lambda t: {"data": entries(t)}, {})
            body = body(texts) if callable(body) else body
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for name, value in {**headers, "Content-Length": len(raw)}.items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    monkeypatch.setattr(embed, "RETRY_WAIT_S", 0.01, raising=False)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{srv.server_port}/v1"
    state.client = lambda **kw: OpenAIEmbeddingClient(state.url, api_key="sk-FAKE", **kw)
    yield state
    srv.shutdown()
    srv.server_close()


def same(got: np.ndarray, texts: list[str], atol: float = 1e-5) -> bool:
    return bool(np.allclose(got, HASH.embed_docs(texts), atol=atol))


# ---------------------------------------------------------------- embeddings API: failures of the server
@pytest.mark.parametrize("status, headers", [(429, {}), (429, {"Retry-After": "0"}), (500, {}), (502, {}), (503, {}), (504, {})])
def test_a_busy_server_is_asked_again(server, status: int, headers: dict):
    server.replies = [(status, {"error": "busy"}, headers)] * 2
    assert same(server.client().embed_docs(["a", "b"]), ["a", "b"])
    assert len(server.requests) == 3


def test_a_cut_off_reply_is_asked_again(server):
    server.replies = [(200, b'{"data": [', {})]
    assert same(server.client().embed_docs(["a"]), ["a"]) and len(server.requests) == 2


def test_retries_end_with_the_message_of_the_server(server):
    server.replies = [(429, {"error": {"message": "quota used up for sk-FAKE"}}, {})] * 50
    with pytest.raises(RuntimeError, match="429.*quota used up") as e:
        server.client().embed_docs(["a"])
    assert server.url in str(e.value) and "sk-FAKE" not in str(e.value)
    assert 2 <= len(server.requests) <= 10


def test_a_refused_request_is_not_repeated(server):
    server.replies = [(401, {"error": {"message": "bad key"}}, {})] * 3
    with pytest.raises(RuntimeError, match="401.*bad key"):
        server.client().embed_docs(["a"])
    assert len(server.requests) == 1


def test_all_attempts_together_stay_within_the_timeout(server):
    server.replies = [(429, {"error": "later"}, {"Retry-After": "30"})] * 5
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="429.*later"):
        server.client(timeout_s=1.0).embed_docs(["a"])
    assert time.monotonic() - t0 < 1.5 and len(server.requests) == 1


def test_an_unreachable_server_is_named(monkeypatch):
    monkeypatch.setattr(embed, "RETRY_WAIT_S", 0.01, raising=False)
    with pytest.raises(RuntimeError, match=r"http://127\.0\.0\.1:9/v1/embeddings"):
        OpenAIEmbeddingClient("http://127.0.0.1:9/v1", api_key="k", timeout_s=2.0).embed_docs(["a"])


def test_one_busy_reply_does_not_fail_a_chat_or_lose_a_fact(server):
    cfg = MemKernelConfig.from_preset(128, provider="mock")
    cfg.retrieval = RetrievalConfig(backend="openai_api", embed_api_base_url=server.url, embed_api_key="sk-FAKE")
    fact = {"op": "ADD", "target_ids": [], "src": "U", "owner": "user", "tier": "durable", "entities": ["svc-a"],
            "fact": "The port of svc-a is 50001", "turn_indices": [0]}

    def handler(messages, kw):
        if kw.get("schema_name") != "memkernel_memory_ops":
            return {"ops": []} if kw.get("schema_name") else "noted"
        return {"ops": [fact] if "50001" in messages[-1]["content"] else []}

    s = MemKernelSession.from_config(cfg, mock_handler=handler)
    busy = (429, {"error": "busy"}, {})
    s.chat("The port of svc-a is 50001")
    server.replies = [busy]
    s.flush()
    assert any("50001" in i["text"] for i in s.store.active_items())
    server.replies = [busy]
    s.chat("Which port?")
    s.close()


# ---------------------------------------------------------------- embeddings API: vectors and texts
@pytest.mark.parametrize("change", [
    lambda d: d[::-1],                                          # another order
    lambda d: [{"embedding": x["embedding"]} for x in d],       # no index
    lambda d: [{**x, "index": 0} for x in d],                   # the same index everywhere says nothing
], ids=["reversed", "no-index", "same-index"])
def test_vectors_are_matched_to_texts(server, change):
    server.replies = [(200, lambda t: {"data": change(entries(t))}, {})]
    assert same(server.client().embed_docs(["a", "b", "c"]), ["a", "b", "c"])


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("change, message", [
    (lambda d: [d[0], d[2]], "2 vectors for 3 texts"),
    (lambda d: d[:0], "0 vectors for 3 texts"),
    (lambda d: d + [d[0]], "4 vectors for 3 texts"),
    (lambda d: [d[0], d[1], {**d[2], "index": 1}], "indexes"),
    (lambda d: [d[0], d[1], {"index": 2, "embedding": d[2]["embedding"][:-1]}], "vectors"),
    (lambda d: [d[0], d[1], {"index": 2}], "vectors"),
], ids=["middle-missing", "none", "too-many", "index-twice", "short-vector", "no-vector"])
def test_an_unusable_reply_is_explained_and_never_cached(server, change, message, use_cache: bool):
    server.replies = [(200, lambda t: {"data": change(entries(t))}, {})]
    client = server.client(use_cache=use_cache)
    with pytest.raises(RuntimeError, match=message) as e:
        client.embed_docs(["a", "b", "c"])
    assert server.url in str(e.value)
    assert same(client.embed_docs(["b"]), ["b"])  # the vector of "c" was kept for "b"
    assert same(client.embed_docs(["a", "b", "c"]), ["a", "b", "c"])


@pytest.mark.parametrize("body", [{"error": {"message": "model not loaded"}}, {"error": "model not loaded"}])
def test_an_error_with_status_200_is_quoted(server, body):
    server.replies = [(200, body, {})]
    with pytest.raises(RuntimeError, match="model not loaded"):
        server.client().embed_docs(["a"])


# ---------------------------------------------------------------- openai_api: ranking and tokens
def api_stack(**kw):
    return build_retrieval_stack(RetrievalConfig(backend="openai_api", embed_api_base_url="http://127.0.0.1:9/v1", **kw))


def test_the_embeddings_decide_the_order_unless_a_reranker_is_asked_for():
    assert api_stack()[2] is None and api_stack(rerank_enabled=False)[2] is None
    assert isinstance(api_stack(rerank_enabled=True)[2], LexReranker)
    assert build_retrieval_stack(RetrievalConfig(backend="cpu_hash"))[2] is not None  # its own default stays


TEXTS = ["", "a", "ab", "abc", "Zoe's cat (Miso) is 3.5 years old; e-mail: zoe@example.org #1", "tab\tand\nnewline",
         "caf\u00e9 \u4e2d\u6587 \U0001f600 mixed with ASCII text", "~}{|`^\\", "\x00\x7f", "Q" * 9]


@pytest.mark.parametrize("text", TEXTS)
def test_tokens_of_the_api_backend_round_trip(text: str):
    tok = api_stack()[0]
    ids = tok.encode(text)
    assert tok.decode(ids) == text and tok.count_tokens(text) == len(ids)
    assert all(0 <= i < 1 << 24 for i in ids)  # a store page keeps three bytes for each token
    assert "".join(tok.decode([i]) for i in ids) == text  # any cut between two tokens is safe


def test_a_token_of_the_api_backend_is_about_as_long_as_that_of_a_model():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    text = "".join(line for line in text.splitlines(True) if line.isascii())
    assert 3.0 < len(text) / api_stack()[0].count_tokens(text) <= 4.0


def test_every_token_number_belongs_to_one_text():
    tok = api_stack()[0]
    ids = [0, 0xD7FF, 0xE000, 0x10FFFF, 0x110000, 0x110000 + 95 ** 2 - 1, 0x110000 + 95 ** 2, 0x110000 + 95 ** 2 + 95 ** 3 - 1,
           0x110000 + 95 ** 2 + 95 ** 3, 0x110000 + 95 ** 2 + 95 ** 3 + 62 ** 4 - 1]
    texts = [tok.decode([i]) for i in ids]
    assert [len(t) for t in texts] == [1, 1, 1, 1, 2, 2, 3, 3, 4, 4] and len(set(texts)) == len(ids)
    assert ids[-1] < 1 << 24


@pytest.mark.parametrize("writer, reader", [("cpu_hash", "openai_api"), ("openai_api", "cpu_hash")])
def test_a_store_loads_with_the_tokenizer_of_the_other_backend(tmp_path: Path, writer: str, reader: str):
    toks = {"cpu_hash": CharTokenizer(), "openai_api": api_stack()[0]}
    facts = ["The port of svc-a is 50001", "Zo\u00eb likes \u4e2d\u6587 and \U0001f600"]
    old = MemKernelStore(toks[writer], HASH, None, config=StoreConfig(capacity_kb=64))
    for f in facts:
        old.write_item(f, entities=["x"])
    old.save(tmp_path / "s.mk")
    new = MemKernelStore.from_file(tmp_path / "s.mk", toks[reader], HASH, None)
    assert [i["text"] for i in new.active_items()] == [i["text"] for i in old.active_items()] == facts
    assert new.snapshot_hash() == old.snapshot_hash()


def test_the_api_backend_keeps_as_many_facts_as_a_model_tokenizer():
    def kept(tok) -> int:
        st = MemKernelStore(tok, HASH, None, config=StoreConfig(capacity_kb=64))
        for i in range(400):
            st.write_item(f"The deployment region of service number {i:03d} is eu-central, owned by team {i % 7} of platform.",
                          entities=[f"service{i}"])
        return len(st.active_items())

    assert kept(api_stack()[0]) > 2 * kept(CharTokenizer())


# ---------------------------------------------------------------- llama_cpp: cache and loading with threads
class FakeEmbedder:
    load_ms = 1.0
    made = 0

    def __init__(self, cfg=None):
        type(self).made += 1
        time.sleep(0.03)

    def embed_full(self, texts, is_query):
        time.sleep(0.001)  # the real call releases the GIL as well
        return HASH.full_docs(texts)


class FakeReranker:
    load_ms = 1.0
    made = 0

    def __init__(self, cfg=None):
        type(self).made += 1
        time.sleep(0.03)

    def score(self, query, docs, instruction):
        time.sleep(0.001)
        return [len(d) / 100 for d in docs]


@pytest.fixture
def local(tmp_path: Path, monkeypatch):
    """Makers of an embedder and a reranker with fake models."""
    (tmp_path / "fake.gguf").touch()
    monkeypatch.setattr(_native, "LlamaEmbedder", type("E", (FakeEmbedder,), {}))
    monkeypatch.setattr(_native, "LlamaReranker", type("R", (FakeReranker,), {}))
    spec = str(tmp_path / "fake.gguf")
    return types.SimpleNamespace(
        embedder=lambda **kw: LlamaCppEmbedder(spec, cache_dir=tmp_path / "cache", **kw),
        reranker=lambda **kw: LlamaCppReranker(spec, cache_dir=tmp_path / "cache", **kw),
        folder=tmp_path / "cache")


def in_threads(n: int, work) -> None:
    errors, start = [], threading.Barrier(n)

    def run(i: int) -> None:
        try:
            start.wait()
            work(i)
        except Exception as e:
            errors.append(repr(e))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_first_calls_from_several_threads_load_the_model_once(local):
    emb, rr = local.embedder(), local.reranker()
    in_threads(4, lambda i: (emb.embed_docs([f"text {i}"]), rr.score("q", [f"doc {i}"])))
    assert _native.LlamaEmbedder.made == 1 and _native.LlamaReranker.made == 1
    assert emb.load() == 0.0 and rr.load() == 0.0


def test_threads_that_miss_the_same_text_keep_the_cache_whole(local):
    emb, rr = local.embedder(), local.reranker()
    texts = [f"text {i}" for i in range(60)]

    def work(i: int) -> None:
        for t in texts:
            assert same(emb.embed_docs([t]), [t], HALF)
            rr.score("q", [t])
            emb.flush()
            rr.flush()

    in_threads(4, work)
    emb.close()
    rr.close()
    again, rr2 = local.embedder(), local.reranker()
    assert same(again.embed_docs(texts), texts, HALF) and again.n_forward == 0
    assert np.allclose(rr2.score("q", texts), [len(t) / 100 for t in texts]) and rr2.n_hit == len(texts)
    assert not [p.name for p in local.folder.rglob("*") if "tmp" in p.name]


def test_two_users_of_a_cache_folder_keep_the_entries_of_both(local):
    a, b = local.embedder(), local.embedder()
    ra, rb = local.reranker(), local.reranker()
    a.embed_docs(["from a"]), b.embed_docs(["from b"])
    ra.score("q", ["from a"]), rb.score("q", ["from b"])
    for model in (a, b, ra, rb):
        model.close()
    c, rc = local.embedder(), local.reranker()
    assert same(c.embed_docs(["from a", "from b"]), ["from a", "from b"], HALF)
    rc.score("q", ["from a", "from b"])
    assert c.n_forward == 0 and rc.n_hit == 2


def test_entries_are_saved_without_close(local, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    emb = LlamaCppEmbedder(str(tmp_path / "fake.gguf"), cache_dir="relative")
    emb.embed_docs(["a"])
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")
    del emb
    gc.collect()
    assert not list((tmp_path / "other").iterdir())
    again = LlamaCppEmbedder(str(tmp_path / "fake.gguf"), cache_dir=tmp_path / "relative")
    again.embed_docs(["a"])
    assert again.n_forward == 0


SESSION_SCRIPT = """
import sys
from memkernel import _native
from memkernel.config import MemKernelConfig
from memkernel.embed import HashEmbedder
from memkernel.session import MemKernelSession

class Model:
    load_ms = 1.0
    def __init__(self, cfg): pass
    def embed_full(self, texts, is_query): return HashEmbedder().full_docs(texts)
    def score(self, query, docs, instruction): return [0.9] * len(docs)
    def encode_tokens(self, text): return [ord(c) for c in text]
    def decode_tokens(self, ids): return "".join(map(chr, ids))

_native.LlamaEmbedder = _native.LlamaReranker = Model
cfg = MemKernelConfig.from_preset(128, provider="mock")
cfg.retrieval.backend = "llama_cpp"
cfg.retrieval.embed_model = cfg.retrieval.rerank_model = "fake.gguf"
s = MemKernelSession.from_config(cfg, mock_handler=lambda m, kw: {"ops": []} if kw.get("schema_name") else "ok")
s.store.write_item("The port of svc-a is 50001", entities=["svc-a"])
s.recall("Which port has svc-a?")
s.close()
print(s.emb.n_forward, s.rr.n_pairs - s.rr.n_hit)
"""


def test_a_second_start_of_a_program_finds_the_entries_of_the_first(tmp_path: Path):
    (tmp_path / "fake.gguf").touch()
    env = {**os.environ, "PYTHONPATH": str(Path(embed.__file__).resolve().parents[1])}
    runs = [subprocess.run([sys.executable, "-c", SESSION_SCRIPT], cwd=tmp_path, env=env, capture_output=True, text=True,
                           timeout=60) for _ in range(2)]
    assert [r.returncode for r in runs] == [0, 0], runs[-1].stderr
    first, second = ([int(n) for n in r.stdout.split()] for r in runs)
    assert min(first) > 0 and second == [0, 0]


def test_the_cache_files_of_the_last_release_are_taken_over(local):
    folder = local.embedder().cache_dir
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vecs.npy", HASH.full_docs(["a", "b"]).astype(np.float16))
    (folder / "keys.json").write_text(json.dumps([LlamaCppEmbedder._key("d", t) for t in ("a", "b")]), encoding="utf-8")
    for texts, n_new in ((["a", "b", "c"], 1), (["a", "b", "c"], 0)):
        emb = local.embedder()
        assert same(emb.embed_docs(texts), texts, HALF) and emb.n_forward == n_new
        emb.close()


@pytest.mark.parametrize("damage", [lambda b: b"", lambda b: b[: len(b) // 2], lambda b: b"not a cache", lambda b: b[:-30] + b"x" * 30])
def test_a_damaged_cache_file_is_ignored(local, damage):
    for make, use in ((local.embedder, lambda m: m.embed_docs(["a"])), (local.reranker, lambda m: m.score("q", ["a"]))):
        first = make()
        want = np.asarray(use(first))
        first.close()
        for path in [p for p in local.folder.rglob("*") if p.is_file()]:
            path.write_bytes(damage(path.read_bytes()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            second = make()
            assert np.allclose(use(second), want, atol=1e-2)
            second.close()
        third = make()
        use(third)
        assert third.n_hit == 1


def test_a_cache_that_cannot_be_saved_does_not_stop_the_answer(local):
    emb = local.embedder()
    emb.embed_docs(["a"])
    local.folder.mkdir(parents=True, exist_ok=True)
    emb.cache_dir.rmdir() if emb.cache_dir.exists() else None
    emb.cache_dir.touch()  # a file where the folder should be
    with pytest.warns(UserWarning, match="cache"):
        emb.flush()
    assert same(emb.embed_docs(["a"]), ["a"], HALF)
    emb.cache_dir.unlink()
    emb.close()  # the entry was kept and is saved now
    again = local.embedder()
    again.embed_docs(["a"])
    assert again.n_forward == 0


def test_a_cache_that_is_off_writes_nothing(local):
    emb, rr = local.embedder(use_cache=False), local.reranker(use_cache=False)
    emb.embed_docs(["a"]), rr.score("q", ["a"]), rr.score("q", ["a"], use_cache=True)
    rr.score("q", ["a"], use_cache=True)
    assert rr.n_hit == 1  # asked for in one call, it works in memory
    emb.close(), rr.close()
    assert not local.folder.exists()
