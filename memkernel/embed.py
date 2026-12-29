"""Pluggable embedding, 0-decode reranker, and tokenizer backends for MemKernel.

Supported backends:
1. llama_cpp: Native C++ llama.cpp Qwen3-Embedding-0.6B (128-dim Matryoshka int8) +
   Qwen3-Reranker-0.6B (shared-prefix KV cache, 2-row yes/no head, GPU CUDA & CPU AVX2).
2. openai_api: Any OpenAI-compatible `/v1/embeddings` API (cloud or llama.cpp/vLLM, zero local GPU). Without a
   reranker the embeddings decide the order, and no fact is left out for being unrelated to the question.
3. cpu_hash:   Deterministic pure-CPU CharTokenizer + HashEmbedder + LexReranker (CI / offline / tests).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import string
import threading
import time
import urllib.error
import urllib.request
import warnings
import weakref
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import common as C
from .config import RetrievalConfig


# ---------------------------------------------------------------- int8 quantization helpers
def quantize_int8(v: np.ndarray) -> tuple[np.ndarray, float]:
    v = np.asarray(v, dtype=np.float32)
    scale = float(np.max(np.abs(v))) or 1.0
    q = np.clip(np.rint(v / scale * 127.0), -127, 127).astype(np.int8)
    return q, float(np.float16(scale))


def quantize_rows_int8(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.atleast_2d(np.asarray(m, dtype=np.float32))
    qs, ss = zip(*(quantize_int8(r) for r in m)) if len(m) else ((), ())
    return (np.stack(qs) if qs else np.zeros((0, m.shape[1]), np.int8)), np.asarray(ss, dtype=np.float16)


def unit_rows_int8(q: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(q).astype(np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def trunc_renorm(x: np.ndarray, dim: int) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)[..., :dim]
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return (y / n).astype(np.float32)


def resolve_gguf_path(spec: str) -> Path:
    """Resolve a GGUF file path across explicit paths, MEMKERNEL_MODEL_DIR, OS cache dirs, and data/models."""
    p = Path(spec).expanduser()
    if p.is_file():
        return p.resolve()
    candidates: list[Path] = []
    env_dir = os.environ.get("MEMKERNEL_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / spec)
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        candidates.append(Path(local_app_data) / "memkernel" / "models" / spec)
    candidates.append(Path.home() / ".cache" / "memkernel" / "models" / spec)
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "models" / spec)
    candidates.append(Path.cwd() / "data" / "models" / spec)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    searched = ", ".join(str(c) for c in [p, *candidates])
    raise FileNotFoundError(f"GGUF model {spec!r} not found (download links: README, section 2). Searched: {searched}")


def available_gguf(spec: str) -> str:
    """`spec`, or the same model in the other precision (Q8_0, BF16) if only that one is installed.

    Vectors of the two precisions are nearly identical (cosine 0.999), so stores work with either.
    """
    swap = {"-q8_0.gguf": "-bf16.gguf", "-bf16.gguf": "-q8_0.gguf"}
    ending = next((e for e in swap if spec.endswith(e)), None)
    if ending is None:
        return spec
    other = spec.removesuffix(ending) + swap[ending]
    for name in (spec, other):
        try:
            resolve_gguf_path(name)
        except FileNotFoundError:
            continue
        if name == other:
            warnings.warn(f"{spec} not found, using {other} instead; scores can differ slightly", stacklevel=3)
        return name
    return spec


# ---------------------------------------------------------------- Pure-CPU deterministic stack
_PRINTABLE = "".join(map(chr, range(32, 127)))
_WORD = string.digits + string.ascii_letters
# Token numbers of PackedTokenizer above the code points: (first number, characters in a token, alphabet).
_TOKEN_GROUPS = (
    (0x110000 + 95 ** 2 + 95 ** 3, 4, _WORD),
    (0x110000 + 95 ** 2, 3, _PRINTABLE),
    (0x110000, 2, _PRINTABLE),
)
_TOKEN_DIGITS = tuple((first, size, {c: i for i, c in enumerate(chars)}) for first, size, chars in _TOKEN_GROUPS)


def _token_text(token: int) -> str:
    """Return the text of a token of CharTokenizer or PackedTokenizer."""
    for first, size, alphabet in _TOKEN_GROUPS:
        if token >= first:
            number, chars = token - first, []
            for _ in range(size):
                number, digit = divmod(number, len(alphabet))
                chars.append(alphabet[digit])
            return "".join(reversed(chars))
    return chr(token)


class CharTokenizer:
    """Zero-dependency Unicode code-point tokenizer (for CPU tests & lightweight mode).

    It also decodes the tokens of PackedTokenizer, so each of the two can read stores written with the other.
    """

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in (text or "")]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(_token_text(int(i)) for i in ids)

    def count_tokens(self, text: str) -> int:
        return len(text or "")


class PackedTokenizer:
    """Zero-dependency tokenizer with up to four ASCII characters in a token, about as many as in one of a model.

    Numbers below 0x110000 are single code points as in CharTokenizer.
    """

    def encode(self, text: str) -> list[int]:
        text, ids, i = text or "", [], 0
        while i < len(text):
            for first, size, digits in _TOKEN_DIGITS:
                values = [digits.get(c) for c in text[i:i + size]]
                if len(values) == size and None not in values:
                    number = 0
                    for v in values:
                        number = number * len(digits) + v
                    ids.append(first + number)
                    i += size
                    break
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(_token_text(int(i)) for i in ids)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


class HashEmbedder:
    """Deterministic character 3-gram random-projection embedder (pure CPU)."""

    def __init__(self, dim: int = C.EMBED_FULL_DIM, buckets: int = 4096, seed: int = 47):
        self.full_dim = int(dim)
        rng = np.random.default_rng(seed)
        self.proj = rng.standard_normal((buckets, self.full_dim)).astype(np.float32)
        self.buckets = buckets
        self.gpu_lock = threading.RLock()

    def _one(self, text: str) -> np.ndarray:
        s = "".join(C.norm_key(text).split())
        v = np.zeros(self.full_dim, dtype=np.float32)
        for i in range(max(1, len(s) - 2)):
            g = s[i:i + 3]
            h = int.from_bytes(hashlib.md5(g.encode("utf-8")).digest()[:4], "little") % self.buckets
            v += self.proj[h]
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def full_docs(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.full_dim), np.float32)

    def full_query(self, text: str) -> np.ndarray:
        return self._one(text)

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_docs(texts), dim)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_query(text), dim)

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names))
        return trunc_renorm(x, dim) if dim else x

    def stats(self) -> dict:
        return {"backend": "cpu_hash"}

    def close(self) -> None:
        pass


class LexReranker:
    """Pure-CPU lexical 2-gram overlap recognition gate (test double / no-GPU fallback)."""

    def __init__(self, sharpness: float = 8.0, center: float = 0.25):
        self.sharpness = float(sharpness)
        self.center = float(center)
        self.gpu_lock = threading.RLock()
        self.n_calls = 0
        self.n_pairs = 0

    @staticmethod
    def _grams(s: str) -> set[str]:
        k = "".join(C.norm_key(s).split())
        return {k[i:i + 2] for i in range(max(1, len(k) - 1))} if k else set()

    def score(
        self,
        query: str,
        docs: Sequence[str],
        instruction: Optional[str] = None,
        use_cache: Optional[bool] = None,
    ) -> list[float]:
        self.n_calls += 1
        self.n_pairs += len(docs)
        gq = self._grams(query)
        out = []
        for d in docs:
            gd = self._grams(d)
            ov = len(gq & gd) / max(1, min(len(gq), len(gd)))
            out.append(float(1.0 / (1.0 + np.exp(-self.sharpness * (ov - self.center)))))
        return out

    def stats(self) -> dict:
        return {"backend": "cpu_lex", "n_calls": self.n_calls, "n_pairs": self.n_pairs}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- OpenAI-compatible Embeddings API
RETRY_STATUS = (429, 500, 502, 503, 504)
RETRY_ATTEMPTS = 5
RETRY_WAIT_S = 0.5  # before the second attempt, doubled before each later one


def _server_message(reply: Any) -> str:
    """Return what a reply says about an error, or the start of the reply."""
    if isinstance(reply, bytes):
        try:
            reply = json.loads(reply)
        except ValueError:
            reply = reply.decode("utf-8", errors="replace")
    error = reply.get("error", reply) if isinstance(reply, dict) else reply
    return C.clean_text(str(error.get("message", error) if isinstance(error, dict) else error))[:300]


class OpenAIEmbeddingClient:
    """Zero-GPU OpenAI-compatible `/v1/embeddings` client (cloud API, llama.cpp, or vLLM)."""

    def __init__(
        self,
        base_url: str,
        model: str = "text-embedding-3-small",
        *,
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        dim: int = C.EMBED_DIM,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
        timeout_s: float = 45.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url if self.base_url.endswith("/embeddings") else f"{self.base_url}/embeddings"
        self.model = model
        self._explicit_key = api_key
        self.api_key_env = api_key_env
        self.dim = int(dim)
        self.timeout_s = float(timeout_s)
        self.use_cache = bool(use_cache)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._cache: dict[str, np.ndarray] = {}
        self.n_requests = 0
        self.n_hit = 0
        self.gpu_lock = threading.RLock()

    def _get_key(self) -> str:
        if self._explicit_key:
            return self._explicit_key.strip()
        C.load_dotenv()
        return os.environ.get(self.api_key_env, "").strip()

    def _error(self, what: str, key: str) -> RuntimeError:
        text = f"embeddings request to {self.url} failed: {what}"
        return RuntimeError(text.replace(key, "***") if key else text)

    def _request(self, texts: list[str]) -> np.ndarray:
        """Return one vector for each text, in the order of the texts. No attempt starts after `timeout_s`."""
        headers = {"Content-Type": "application/json", "User-Agent": "memkernel/0.1"}
        key = self._get_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = json.dumps({"model": self.model, "input": texts}, ensure_ascii=False).encode("utf-8")
        deadline = time.monotonic() + self.timeout_s
        attempt = 0
        while True:
            attempt += 1
            wait = RETRY_WAIT_S * 2 ** (attempt - 1)
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=max(0.01, deadline - time.monotonic())) as resp:
                    reply = json.loads(resp.read())
            except urllib.error.HTTPError as e:
                with e:
                    try:
                        what = f"HTTP {e.code}: {_server_message(e.read())}"
                    except OSError:
                        what = f"HTTP {e.code}"
                if e.code not in RETRY_STATUS:
                    raise self._error(what, key) from None
                after = (e.headers.get("Retry-After") or "").strip()
                wait = max(wait, int(after)) if after.isdecimal() else wait
            except (OSError, http.client.HTTPException, ValueError) as e:  # no connection, cut off, not JSON
                what = f"{type(e).__name__}: {e}"
            else:
                self.n_requests += 1
                return self._vectors(reply, len(texts), key)
            if attempt == RETRY_ATTEMPTS or time.monotonic() + wait >= deadline:
                raise self._error(what, key)
            time.sleep(wait)

    def _vectors(self, reply: Any, n_texts: int, key: str) -> np.ndarray:
        """Return the vectors of a reply in the order of the texts, or raise if it does not hold one for each text."""
        data = reply.get("data") if isinstance(reply, dict) else None
        if not isinstance(data, list):
            raise self._error(f"the reply holds no vectors: {_server_message(reply)}", key)
        if len(data) != n_texts:
            raise self._error(f"the reply holds {len(data)} vectors for {n_texts} texts", key)
        try:
            index = [int(d.get("index") or 0) for d in data]
            vecs = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        except (AttributeError, KeyError, TypeError, ValueError):
            vecs = np.zeros(0)
        if vecs.ndim != 2 or not vecs.size or not np.isfinite(vecs).all():
            raise self._error("the vectors in the reply are missing, of different lengths or not numbers", key)
        if len(set(index)) == 1:  # the server does not number its vectors
            return vecs
        if sorted(index) != list(range(n_texts)):
            raise self._error(f"the indexes in the reply do not match the {n_texts} texts", key)
        return vecs[np.argsort(index)]

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [hashlib.sha1(f"{self.model}\x00{kind}\x00{t}".encode("utf-8")).hexdigest() for t in texts]
        found = {k: self._cache[k] for k in keys if k in self._cache}
        self.n_hit += sum(k in found for k in keys)
        miss = {k: t for k, t in zip(keys, texts) if k not in found}
        if miss:
            new = dict(zip(miss, self._request(list(miss.values()))))
            found.update(new)
            if self.use_cache:
                self._cache.update(new)
        return np.stack([found[k] for k in keys]).astype(np.float32)

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        mat = self._get("d", list(texts))
        return trunc_renorm(mat, min(dim, mat.shape[-1])) if len(mat) else np.zeros((0, dim), np.float32)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        mat = self._get("q", [text])
        return trunc_renorm(mat[0], min(dim, mat.shape[-1]))

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        mat = self._get("d", list(names))
        if not len(mat):
            return np.zeros((0, dim or self.dim), np.float32)
        return trunc_renorm(mat, min(dim, mat.shape[-1])) if dim else trunc_renorm(mat, mat.shape[-1])

    def stats(self) -> dict:
        return {"backend": "openai_api", "model": self.model, "n_requests": self.n_requests, "n_hit": self.n_hit}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- Native llama.cpp C++ stack
class _SavedCache:
    """Computed values by key, shared by threads, and through one file by all users of a folder.

    `entries` may be read without a lock. Without a path nothing is saved. New entries are saved after every
    `save_every`, by `save`, and when `owner` is no longer used or the program ends.
    """

    def __init__(self, owner: object, path: Optional[Path], read: Callable[[Path], dict[str, Any]],
                 write: Callable[[Path, dict[str, Any]], None], save_every: int):
        self.entries: dict[str, Any] = {}
        self._path = path.absolute() if path is not None else None  # the current folder may be another one at the end
        self._read, self._write, self._save_every = read, write, save_every
        self._lock = threading.Lock()
        self._n_new = 0
        self._next_save = save_every
        self._stamp: Optional[tuple[int, int]] = None  # of the file whose entries are all known
        if path is not None:
            self._load()
            weakref.finalize(owner, self.save)

    def _load(self) -> None:
        try:
            found = self._read(self._path)
        except FileNotFoundError:
            return
        except (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as e:
            warnings.warn(f"ignoring the cache file {self._path}, it cannot be read: {e}", stacklevel=2)
            return
        for k, v in found.items():
            self.entries.setdefault(k, v)

    def add(self, new: dict[str, Any]) -> None:
        with self._lock:
            self.entries.update(new)
            self._n_new += len(new)
            due = self._path is not None and self._n_new >= self._next_save
        if due:
            self.save()

    def save(self) -> None:
        """Write all entries to the file, and take over those that another user of the folder has saved there."""
        with self._lock:
            if self._path is None or not self._n_new:
                return
            tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                if self._path.exists() and self._stamp_of(self._path) != self._stamp:
                    self._load()
                try:
                    self._write(tmp, self.entries)
                    stamp = self._stamp_of(tmp)
                    tmp.replace(self._path)
                finally:
                    tmp.unlink(missing_ok=True)
            except OSError as e:
                self._next_save = self._n_new + self._save_every  # not again with every new entry
                warnings.warn(f"cannot save the cache file {self._path}: {e}", stacklevel=2)
            else:
                self._stamp, self._n_new, self._next_save = stamp, 0, self._save_every

    @staticmethod
    def _stamp_of(path: Path) -> tuple[int, int]:
        st = path.stat()
        return st.st_mtime_ns, st.st_size


def _read_vectors(path: Path) -> dict[str, np.ndarray]:
    if path.exists():
        with np.load(path) as saved:
            keys, vecs = saved["keys"].astype(str).tolist(), saved["vecs"]
    else:  # up to v1.4 the keys were in a file of their own
        keys, vecs = C.read_json(path.with_name("keys.json"), []), np.load(path.with_name("vecs.npy"))
    if vecs.ndim != 2 or len(keys) != len(vecs):
        raise ValueError("keys and vectors do not match")
    return dict(zip(keys, vecs))


def _write_vectors(path: Path, entries: dict[str, np.ndarray]) -> None:
    with open(path, "wb") as f:
        np.savez(f, keys=np.array(list(entries), dtype="S"), vecs=np.stack(list(entries.values())).astype(np.float16))


def _read_scores(path: Path) -> dict[str, float]:
    return {k: float(v) for k, v in dict(json.loads(path.read_text(encoding="utf-8"))).items()}


def _write_scores(path: Path, entries: dict[str, float]) -> None:
    path.write_text(json.dumps(entries), encoding="utf-8")


class LlamaCppTokenizer:
    """Tokenizer backed directly by the loaded llama.cpp embedder GGUF vocab (zero HF dependency)."""

    def __init__(self, embedder: "LlamaCppEmbedder"):
        self._embedder = embedder

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        self._embedder.load()
        return list(self._embedder._native.encode_tokens(text))

    def decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        self._embedder.load()
        return str(self._embedder._native.decode_tokens([int(i) for i in ids]))

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


class LlamaCppEmbedder:
    """Native C++ llama.cpp Qwen3-Embedding-0.6B with Matryoshka truncation, int8 quantization & disk cache."""

    def __init__(
        self,
        model_path: str = C.DEFAULT_EMBED_MODEL,
        *,
        device: Optional[str] = None,
        n_gpu_layers: int = 999,
        n_threads: int = 0,
        flash_attn: bool = True,
        max_len: int = 512,
        cache_dir: Path | str = ".memkernel_cache/retrieval",
        gpu_lock=None,
        lazy: bool = True,
        use_cache: bool = True,
    ):
        self.model_spec = available_gguf(str(model_path))
        self.device = device
        self.n_gpu_layers = 0 if (device and device.lower() == "cpu") else int(n_gpu_layers)
        self.n_threads = int(n_threads)
        self.flash_attn = bool(flash_attn)
        self.max_len = int(max_len)
        stem = Path(self.model_spec).stem
        self.cache_dir = Path(cache_dir) / f"emb_{stem}"
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache = bool(use_cache)
        self._native = None
        self._resolved_path: Optional[Path] = None
        self._cache = _SavedCache(self, self.cache_dir / "vecs.npz" if self.use_cache else None,
                                  _read_vectors, _write_vectors, save_every=2000)
        self.n_forward = 0
        self.n_hit = 0
        self.forward_ms = 0.0
        self.load_ms = 0.0
        if not lazy:
            self.load()

    def flush(self) -> None:
        self._cache.save()

    @staticmethod
    def _key(kind: str, text: str) -> str:
        return hashlib.sha1((kind + "\x00" + text).encode("utf-8")).hexdigest()

    def load(self) -> float:
        if self._native is not None:
            return 0.0
        from . import _native as mk_native

        p = resolve_gguf_path(self.model_spec)
        self._resolved_path = p
        cfg = mk_native.LlamaBackendConfig()
        cfg.model_path = str(p)
        cfg.n_gpu_layers = self.n_gpu_layers
        cfg.n_ctx = 1024
        cfg.n_batch = 1024
        cfg.n_ubatch = 1024
        cfg.max_len = self.max_len
        cfg.n_threads = self.n_threads
        cfg.n_threads_batch = self.n_threads
        cfg.flash_attn = self.flash_attn
        with self.gpu_lock:
            if self._native is not None:  # another thread was faster
                return 0.0
            self._native = mk_native.LlamaEmbedder(cfg)
            self.load_ms = round(float(self._native.load_ms), 1)
        return self.load_ms

    def _forward(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        self.load()
        t0 = time.perf_counter()
        with self.gpu_lock:
            res = np.asarray(self._native.embed_full(texts, is_query), dtype=np.float32)
        self.forward_ms += (time.perf_counter() - t0) * 1000.0
        self.n_forward += len(texts)
        return res

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        if not self.use_cache:
            return self._forward(texts, is_query=(kind == "q"))
        keys = [self._key(kind, t) for t in texts]
        entries = self._cache.entries
        miss = {k: t for k, t in zip(keys, texts) if k not in entries}
        self.n_hit += sum(k not in miss for k in keys)
        if miss:
            vecs = self._forward(list(miss.values()), is_query=(kind == "q"))
            self._cache.add({k: v.astype(np.float16) for k, v in zip(miss, vecs)})
        return np.stack([entries[k] for k in keys]).astype(np.float32)

    def full_docs(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        return self._get("d", texts) if texts else np.zeros((0, C.EMBED_FULL_DIM), np.float32)

    def full_query(self, text: str) -> np.ndarray:
        return self._get("q", [text])[0]

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_docs(texts), dim)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_query(text), dim)

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names))
        return trunc_renorm(x, dim) if dim else x

    def stats(self) -> dict:
        return {
            "backend": "llama_cpp",
            "model": str(self._resolved_path or self.model_spec),
            "n_gpu_layers": self.n_gpu_layers,
            "n_forward": self.n_forward,
            "n_hit": self.n_hit,
            "forward_ms": round(self.forward_ms, 1),
            "load_ms": self.load_ms,
        }

    def close(self) -> None:
        self.flush()
        self._native = None


class LlamaCppReranker:
    """Native C++ llama.cpp 0-decode shared-prefix Qwen3-Reranker-0.6B (2-row yes/no head)."""

    def __init__(
        self,
        model_path: str = C.DEFAULT_RERANK_MODEL,
        *,
        device: Optional[str] = None,
        n_gpu_layers: int = 999,
        chunk_size: int = 8,
        n_threads: int = 0,
        flash_attn: bool = True,
        max_len: int = 1024,
        cache_dir: Path | str = ".memkernel_cache/retrieval",
        gpu_lock=None,
        lazy: bool = True,
        use_cache: bool = True,
        instruction: str = C.RERANK_DEFAULT_INSTRUCTION,
    ):
        self.model_spec = available_gguf(str(model_path))
        self.device = device
        self.n_gpu_layers = 0 if (device and device.lower() == "cpu") else int(n_gpu_layers)
        self.chunk_size = max(1, int(chunk_size))
        self.n_threads = int(n_threads)
        self.flash_attn = bool(flash_attn)
        self.max_len = int(max_len)
        stem = Path(self.model_spec).stem
        self.cache_dir = Path(cache_dir) / f"rerank_{stem}"
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache = bool(use_cache)
        self.instruction = instruction
        self._native = None
        self._resolved_path: Optional[Path] = None
        self._cache = _SavedCache(self, self.cache_dir / "scores.json" if self.use_cache else None,
                                  _read_scores, _write_scores, save_every=500)
        self.n_calls = 0
        self.n_pairs = 0
        self.n_hit = 0
        self.forward_ms = 0.0
        self.load_ms = 0.0
        self.last_ms = 0.0
        if not lazy:
            self.load()

    def load(self) -> float:
        if self._native is not None:
            return 0.0
        from . import _native as mk_native

        p = resolve_gguf_path(self.model_spec)
        self._resolved_path = p
        cfg = mk_native.LlamaBackendConfig()
        cfg.model_path = str(p)
        cfg.n_gpu_layers = self.n_gpu_layers
        cfg.chunk_size = self.chunk_size
        n_ctx = 2048 if self.chunk_size <= 8 else (3072 if self.chunk_size <= 32 else 4096)
        cfg.n_ctx = n_ctx
        cfg.n_batch = n_ctx
        cfg.n_ubatch = n_ctx
        cfg.max_len = self.max_len
        cfg.n_threads = self.n_threads
        cfg.n_threads_batch = self.n_threads
        cfg.flash_attn = self.flash_attn
        with self.gpu_lock:
            if self._native is not None:  # another thread was faster
                return 0.0
            self._native = mk_native.LlamaReranker(cfg)
            self.load_ms = round(float(self._native.load_ms), 1)
        return self.load_ms

    @staticmethod
    def _ckey(instruction: str, query: str, doc: str) -> str:
        return hashlib.sha1(f"{instruction}\x00{query}\x00{doc}".encode("utf-8")).hexdigest()

    def flush(self) -> None:
        self._cache.save()

    def score(
        self,
        query: str,
        docs: Sequence[str],
        instruction: Optional[str] = None,
        use_cache: Optional[bool] = None,
    ) -> list[float]:
        docs = list(docs)
        if not docs:
            return []
        ins = instruction or self.instruction
        cache_on = self.use_cache if use_cache is None else bool(use_cache)
        self.n_calls += 1
        self.n_pairs += len(docs)
        keys = [self._ckey(ins, query, d) for d in docs] if cache_on else []
        scores: list[Optional[float]] = [self._cache.entries.get(k) for k in keys] if cache_on else [None] * len(docs)
        miss = [i for i, s in enumerate(scores) if s is None]
        self.n_hit += len(docs) - len(miss)
        if miss:
            self.load()
            sub = [docs[i] for i in miss]
            t0 = time.perf_counter()
            with self.gpu_lock:
                got = self._native.score(query, sub, ins)
            ms = (time.perf_counter() - t0) * 1000.0
            self.forward_ms += ms
            self.last_ms = ms
            for i, s in zip(miss, got):
                scores[i] = float(s)
            if cache_on:
                self._cache.add({keys[i]: scores[i] for i in miss})
        else:
            self.last_ms = 0.0
        return [float(s) for s in scores]

    @property
    def is_encoder(self) -> bool:
        return bool(self._native.is_encoder) if self._native is not None else False

    @property
    def model_arch(self) -> str:
        return str(self._native.model_arch) if self._native is not None else ""

    def stats(self) -> dict:
        return {
            "backend": "llama_cpp",
            "model": str(self._resolved_path or self.model_spec),
            "n_gpu_layers": self.n_gpu_layers,
            "chunk_size": self.chunk_size,
            "is_encoder": self.is_encoder,
            "model_arch": self.model_arch,
            "n_calls": self.n_calls,
            "n_pairs": self.n_pairs,
            "n_hit": self.n_hit,
            "forward_ms": round(self.forward_ms, 1),
            "load_ms": self.load_ms,
        }

    def close(self) -> None:
        self.flush()
        self._native = None


# ---------------------------------------------------------------- Factory
def build_retrieval_stack(cfg: RetrievalConfig, *, gpu_lock=None, lazy: bool = True):
    """Build (tokenizer, embedder, reranker_or_None) from RetrievalConfig."""
    backend = (cfg.backend or "llama_cpp").lower()
    lock = gpu_lock if gpu_lock is not None else threading.RLock()
    cache_root = Path(cfg.cache_dir)
    # LexReranker knows only spelling, so it would undo the order that real embeddings give.
    rerank = backend != "openai_api" if cfg.rerank_enabled is None else cfg.rerank_enabled

    if backend == "cpu_hash":
        return CharTokenizer(), HashEmbedder(), (LexReranker() if rerank else None)

    if backend == "openai_api":
        if not cfg.embed_api_base_url:
            raise ValueError("retrieval.embed_api_base_url is required when backend='openai_api'")
        emb = OpenAIEmbeddingClient(
            base_url=cfg.embed_api_base_url,
            model=cfg.embed_api_model,
            api_key=cfg.embed_api_key,
            api_key_env=cfg.embed_api_key_env,
            dim=cfg.embed_dim,
            cache_dir=cache_root / "emb_api",
            use_cache=cfg.use_cache,
        )
        return PackedTokenizer(), emb, (LexReranker() if rerank else None)

    if backend == "llama_cpp":
        emb = LlamaCppEmbedder(
            model_path=cfg.embed_model,
            device=cfg.device,
            n_gpu_layers=cfg.n_gpu_layers,
            n_threads=cfg.n_threads,
            flash_attn=cfg.flash_attn,
            cache_dir=cache_root,
            gpu_lock=lock,
            lazy=lazy,
            use_cache=cfg.use_cache,
        )
        tok = LlamaCppTokenizer(emb)
        rr = (
            LlamaCppReranker(
                model_path=cfg.rerank_model,
                device=cfg.device,
                n_gpu_layers=cfg.n_gpu_layers,
                chunk_size=cfg.rerank_chunk_size,
                n_threads=cfg.n_threads,
                flash_attn=cfg.flash_attn,
                cache_dir=cache_root,
                gpu_lock=lock,
                lazy=lazy,
                use_cache=cfg.use_cache,
            )
            if rerank
            else None
        )
        return tok, emb, rr

    raise ValueError(f"unknown retrieval backend {cfg.backend!r}")
