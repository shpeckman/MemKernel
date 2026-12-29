"""Core engineering utilities, text primitives, and static elegance auditor for MemKernel.

Design red lines:
- Zero top-level torch imports (pure CPU unit tests work out of the box).
- Zero semantic or sentence-pattern regexes: this module holds the ONLY 5 pure-engineering
  structural regexes in the entire core engine (limit <= 15).
- Zero dynamic per-turn hint strings.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Iterable, Optional

MIN_CAPACITY_KB = 32
MIN_CAPACITY_BYTES = MIN_CAPACITY_KB * 1024

DEFAULT_EMBED_MODEL = "qwen3-embedding-0.6b-q8_0.gguf"
DEFAULT_RERANK_MODEL = "qwen3-reranker-0.6b-q8_0.gguf"
EMBED_FULL_DIM = 1024
EMBED_DIM = 128
EMBED_QUERY_TASK = "Given a question, retrieve the stored memory notes that answer it"
RERANK_DEFAULT_INSTRUCTION = "Given a question, retrieve the stored memory notes that answer it"

# Pure-engineering structural regex primitives (5 total across core engine; budget <= 15).
_RE_WS = re.compile(r"\s+")
_RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RE_XML_TAG = re.compile(
    r"</?(?:profile|recalled_memory|tool_response|memory|system|docs|user|assistant)\b[^>]*>",
    re.IGNORECASE,
)
_RE_DOCS_TAG = re.compile(r"<(?=/?docs)", re.IGNORECASE)
_RE_HARD_LIT = re.compile(
    r"(?:"
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:[./:_\\-][A-Za-z0-9_]+)+\b"
    r"|\b[A-Z]{2,}[0-9A-Z_]*\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b\d+(?:[-/.:]\d+)+\b"
    r"|\b\d{3,}\b"
    r")"
)
_RE_CODE_WORD = re.compile(r"[^\W\d]\w*|\d+(?:\.\d+)*")  # one name or number
_RE_CODE_NAME = re.compile(  # A::B, CamelCase, .method, snake_case, 1.2, 30
    r"[A-Z]\w*(?:::[A-Z]\w*)+|[A-Z][a-z]\w*[A-Z]\w*|(?<=[\w)\]])\.[a-z_]\w*|\b[a-z]+(?:_[a-z0-9]+)+|\b\d+(?:\.\d+)+\b|\b\d{2,}\b"
)
_RE_NORM_SEP = re.compile(r"[^\w\u4e00-\u9fff]+")


# A .env file belongs to whoever wrote the current folder, so only these names are read from it.
DOTENV_SETTINGS = frozenset({
    "MEMKERNEL_CAPACITY_KB", "MEMKERNEL_MODEL", "MEMKERNEL_PROVIDER", "MEMKERNEL_WINDOW_K",
    "MEMKERNEL_RETRIEVAL_BACKEND", "MEMKERNEL_BASE_URL",
})
DOTENV_KEY_SUFFIX = "_API_KEY"


def _dotenv_value(raw: str) -> str:
    """Return the value of a .env line without its quotes or its comment."""
    v = raw.strip()
    if v[:1] in ("'", '"') and (end := v.find(v[0], 1)) > 0:
        return v[1:end]
    if v.startswith("#"):
        return ""
    return v.replace("\t#", " #").split(" #", 1)[0].rstrip()


def load_dotenv(path: Optional[Path] = None) -> dict[str, str]:
    """Return the allowed settings of a .env file (default: in the current folder), and export its API keys.

    A variable that is already set in the environment keeps its value. Names outside the allowlist are ignored.
    """
    p = Path(path) if path is not None else Path.cwd() / ".env"
    found: dict[str, str] = {}
    try:
        text = p.read_text(encoding="utf-8-sig", errors="replace") if p.is_file() else ""
    except OSError:
        return found
    for line in text.splitlines():
        name, eq, raw = line.strip().partition("=")
        name = name.removeprefix("export ").strip()
        value = _dotenv_value(raw)
        allowed = name in DOTENV_SETTINGS or name.endswith(DOTENV_KEY_SUFFIX)
        if eq and value and allowed and not name.startswith("#") and "\0" not in line:
            found.setdefault(name, value)
    for name, value in found.items():
        if name.endswith(DOTENV_KEY_SUFFIX):
            os.environ.setdefault(name, value)
    return found


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def read_jsonl(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def append_jsonl(path, row) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def percentile(xs: Iterable[float], q: float) -> float:
    s = sorted(float(x) for x in xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def summarize(xs: Iterable[float], nd: int = 2) -> dict:
    v = [float(x) for x in xs]
    if not v:
        return {"n": 0}
    return {
        "n": len(v),
        "mean": round(sum(v) / len(v), nd),
        "p50": round(percentile(v, 0.5), nd),
        "p95": round(percentile(v, 0.95), nd),
        "min": round(min(v), nd),
        "max": round(max(v), nd),
    }


def vram_stats(reset_peak: bool = False) -> dict:
    """Inspect CUDA memory via native llama.cpp/ggml backend API (never invokes nvidia-smi or torch)."""
    _ = reset_peak
    try:
        from . import _native
        info = _native.query_gpu_mem_info()
    except Exception:
        return {"cuda": False}
    if not info.available:
        return {"cuda": False}
    return {
        "cuda": True,
        "device": info.device_name,
        "used_vram_mb": round(float(info.used_mb), 1),
        "free_vram_mb": round(float(info.free_mb), 1),
        "total_vram_mb": round(float(info.total_mb), 1),
    }


# ---------------------------------------------------------------- Pure-engineering text primitives
def clean_text(text: str) -> str:
    """Strip control characters, apply NFKC normalization, and collapse whitespace."""
    s = unicodedata.normalize("NFKC", text or "")
    s = _RE_CTRL.sub(" ", s)
    return _RE_WS.sub(" ", s).strip()


def norm_key(text: str) -> str:
    """Case- and delimiter-insensitive normalization key for sparse matching and canonical lookup."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _RE_NORM_SEP.sub(" ", s)
    return _RE_WS.sub(" ", s).strip()


def neutralize_xml(text: str) -> str:
    """Neutralize structural tags inside memory or untrusted tool outputs to prevent prompt breakout."""
    if not text:
        return ""
    return _RE_XML_TAG.sub(lambda m: "[" + m.group(0).strip("<>") + "]", text)


def extract_hard_literals(text: str) -> list[str]:
    """Extract structural hard literals (paths, delimited identifiers, ALLCAPS, camelCase, dates/versions, >=3-digit numbers)."""
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for m in _RE_HARD_LIT.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            out.append(tok)
    return out


def truncate_bytes_utf8(text: str, max_bytes: int) -> str:
    b = (text or "").encode("utf-8")
    if len(b) <= max_bytes:
        return text or ""
    return b[:max_bytes].decode("utf-8", errors="ignore")


# ---------------------------------------------------------------- Static AST Elegance Audit
ELEGANCE_CORE_FILES = ("common.py", "store.py", "ops.py", "session.py")  # must exist
ELEGANCE_NO_RE_FILES = ("store.py", "ops.py", "session.py")
ELEGANCE_LINE_FILES = ("common.py", "ops.py", "session.py")
FORBIDDEN_HINT_SYMBOLS = (
    "NO_RECALL_HINT", "TELL_HINT", "ASK_SELF_HINT", "AI_CALL_HINT", "ECHO_HINT",
    "NAME_HINT", "STYLE_HINT", "LIVE_R1", "LIVE_R2", "LIVE_R3", "LIVE_R4",
    "LIVE_R5", "LIVE_R6", "LIVE_R7", "LIVE_R8", "LIVE_R9", "LIVE_R10", "LIVE_R11", "LIVE_R12",
)


def _count_re_calls_ast(tree: ast.AST) -> list[dict]:
    """Return every call into the `re` module, including calls through import aliases."""
    modules: set[str] = set()
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.asname or a.name for a in node.names if a.name == "re")
        elif isinstance(node, ast.ImportFrom) and node.module == "re" and not node.level:
            names.update({a.asname or a.name: a.name for a in node.names})
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in modules:
            hits.append({"func": f"re.{f.attr}", "lineno": node.lineno})
        elif isinstance(f, ast.Name) and f.id in names:
            hits.append({"func": f"re.{names[f.id]}", "lineno": node.lineno})
    return hits


def _find_forbidden_symbols(tree: ast.AST) -> list[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_HINT_SYMBOLS:
            found.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for sym in FORBIDDEN_HINT_SYMBOLS:
                if sym in node.value:
                    found.add(sym)
    return sorted(found)


def audit_elegance(
    root: Optional[Path] = None,
    max_re_calls: int = 15,
    max_core_lines: int = 2500,
) -> dict:
    """Check the code limits of every Python file in the package. This is not a security or quality review.

    Limits: at most `max_re_calls` calls into `re` in total and none in store.py, ops.py and session.py;
    at most `max_core_lines` lines in common.py, ops.py and session.py together; no per-turn hint symbols;
    no missing core file.
    """
    pkg_root = Path(root) if root is not None else Path(__file__).resolve().parent
    per_file: dict[str, dict] = {}
    total_re = 0
    core_lines = 0
    violations: list[str] = []

    found = {p.relative_to(pkg_root).as_posix(): p for p in sorted(pkg_root.rglob("*.py"))}
    for fname in ELEGANCE_CORE_FILES:
        if fname not in found:
            per_file[fname] = {"exists": False, "lines": 0, "re_calls": 0, "re_details": [], "forbidden_symbols": []}
            violations.append(f"core file {fname} is missing")

    for fname, p in found.items():
        src = p.read_text(encoding="utf-8")
        lines = len(src.splitlines())
        tree = ast.parse(src, filename=fname)
        re_hits = _count_re_calls_ast(tree)
        forb = [] if fname == "common.py" else _find_forbidden_symbols(tree)  # common.py defines the list
        per_file[fname] = {
            "exists": True,
            "lines": lines,
            "re_calls": len(re_hits),
            "re_details": re_hits,
            "forbidden_symbols": forb,
        }
        total_re += len(re_hits)
        if fname in ELEGANCE_LINE_FILES:
            core_lines += lines
        if re_hits and fname in ELEGANCE_NO_RE_FILES:
            violations.append(f"{fname} must not call re.*, found at lines {[h['lineno'] for h in re_hits]}")
        if forb:
            violations.append(f"{fname} contains forbidden dynamic hint symbols: {forb}")

    if total_re > max_re_calls:
        violations.append(f"total re.* calls {total_re} exceeds hard limit {max_re_calls}")
    if core_lines > max_core_lines:
        violations.append(f"core 3-file lines {core_lines} exceeds hard limit {max_core_lines}")

    return {
        "ok": len(violations) == 0,
        "total_re_calls": total_re,
        "max_re_calls": max_re_calls,
        "core_3file_lines": core_lines,
        "max_core_lines": max_core_lines,
        "per_file": per_file,
        "violations": violations,
    }
