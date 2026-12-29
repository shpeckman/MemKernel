"""Unified configuration system for MemKernel (configurable byte budget, pluggable LLMs, persona, prompt & sleep knobs)."""
from __future__ import annotations

import difflib
import json
import numbers
import os
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from functools import partial
from pathlib import Path
from typing import Any, Optional, Union, get_args, get_origin, get_type_hints

from . import common as C


def default_tx_bytes(capacity_bytes: int) -> int:
    """Compute a safe transaction workspace budget scaled to physical capacity."""
    if capacity_bytes <= 65536:
        return 2816
    # Scale gently up to 32 KB workspace for multi-MB stores while keeping overhead tiny
    return min(32768, max(2816, (capacity_bytes // 32) & ~63))


def recommended_k_cand(capacity_kb: int) -> int:
    """Recommended coarse candidate pool size before the 0-decode reranker gate."""
    if capacity_kb <= 48:
        return 16
    if capacity_kb < 128:
        return 24
    return 32


DEFAULT_CAPACITY_KB = 128
JSON_SCHEMA_MODES = ("strict", "json_object", "prompt")
LOCAL_KEY = "EMPTY"  # placeholder for servers that need no key; not a secret
SECRET_HEADER_WORDS = ("auth", "cookie", "key", "secret", "token")


def _unused(default: Any) -> Any:
    """Declare an option that has no effect any more and exists only so that old files and callers keep working."""
    return field(default=default, metadata={"unused": True})


def _secret(**kwargs: Any) -> Any:
    """Declare an option whose value must not appear in saved files or error messages."""
    return field(metadata={"secret": True}, **kwargs)


def _fits(value: Any, hint: Any) -> bool:
    """Return whether a value has the type that an annotation asks for. A bool is not a number."""
    origin, args = get_origin(hint), get_args(hint)
    if origin is Union:
        return any(_fits(value, a) for a in args)
    if origin is list:
        return isinstance(value, (list, tuple)) and all(_fits(v, args[0]) for v in value)
    if origin is dict:
        return isinstance(value, Mapping) and all(_fits(k, args[0]) and _fits(v, args[1]) for k, v in value.items())
    if hint in (int, float):
        return isinstance(value, numbers.Integral if hint is int else numbers.Real) and not isinstance(value, bool)
    return isinstance(value, (str, os.PathLike) if hint is str else hint)


def _unknown(what: str, name: Any, valid: Iterable[str]) -> ValueError:
    """Return the error for a name that does not exist, with the closest valid names."""
    names = list(valid)
    near = difflib.get_close_matches(str(name), names, n=1)
    return ValueError(f"unknown {what}, " + (f"did you mean {near[0]}?" if near else f"expected one of: {', '.join(names)}"))


def _checked_options(section: str, cls: type, options: Any) -> dict[str, Any]:
    """Return the options of one config section after checking their names and types."""
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise ValueError(f"config section {section} must hold named options, got {type(options).__name__}")
    hints, meta = get_type_hints(cls), {f.name: f for f in fields(cls)}
    for name, value in options.items():
        if name not in hints:
            raise _unknown(f"option {section}.{name}", name, hints)
        if not _fits(value, hints[name]):
            shown = type(value).__name__ if meta[name].metadata.get("secret") else repr(value)
            raise ValueError(f"{section}.{name} must be of type {meta[name].type}, got {shown}")
    return dict(options)


def _store_sizes(capacity_kb: Optional[int], capacity_bytes: Optional[int], tx_bytes: Optional[int]) -> dict[str, int]:
    """Return all three sizes of a store, computing those that are None."""
    if capacity_bytes is None:
        capacity_bytes = int(DEFAULT_CAPACITY_KB if capacity_kb is None else capacity_kb) * 1024
    capacity_bytes = int(capacity_bytes)
    if capacity_kb is not None and int(capacity_kb) != capacity_bytes // 1024:
        raise ValueError(
            f"capacity_kb={capacity_kb} and capacity_bytes={capacity_bytes} disagree; give only one of them "
            f"(with dataclasses.replace, set the other one and tx_bytes to None)"
        )
    if capacity_bytes < C.MIN_CAPACITY_BYTES:
        raise ValueError(
            f"capacity_bytes={capacity_bytes} below minimum supported budget {C.MIN_CAPACITY_BYTES} (32 KB)"
        )
    return {
        "capacity_kb": capacity_bytes // 1024,
        "capacity_bytes": capacity_bytes,
        "tx_bytes": default_tx_bytes(capacity_bytes) if tx_bytes is None else tx_bytes,
    }


DEFAULT_PERSONA_PROMPT = (
    "You are a helpful, direct, natural assistant for both everyday conversation and software engineering."
)


@dataclass
class StoreConfig:
    """Configurable fixed-byte 5-zone semantic paging store configuration.

    capacity_kb and capacity_bytes are the same size in two units: give one of them, or assign to either later.
    """

    capacity_kb: Optional[int] = None  # None: DEFAULT_CAPACITY_KB, or what capacity_bytes says
    capacity_bytes: Optional[int] = None
    page_tokens: int = 16
    dim: int = C.EMBED_DIM
    tx_bytes: Optional[int] = None  # None: computed from the capacity
    # Tuned zone balance multipliers (locked from empirical 32 KB studies)
    index_mult: float = 1.42
    ent_mult: float = 0.95
    edge_mult: float = 0.48
    item_mult: float = 0.95
    # Watermarks & capacity guards
    low_water_online: float = 0.93
    low_water_sleep: float = 0.90
    low_water_archive: float = 0.75
    archive_superseded: bool = True
    history_coarse_penalty: float = 0.15
    max_entities_per_item: int = 3
    max_name_bytes: int = 28
    theta_syn: float = 0.84
    merge_entities_by_embedding: bool = True
    tool_chunk_tokens: int = 120
    tool_max_chunks: int = 6
    style_max_tokens: int = 60
    # Retrieval & recognition gate knobs
    m_dense: int = _unused(24)
    k_cand: int = 24
    k_one_hop_reserve: int = _unused(6)
    use_one_hop: bool = True
    use_reranker: bool = True
    use_tier_eviction: bool = True
    tau_rel: float = 0.05
    tau_gate: float = 0.10
    read_token_budget: int = 512
    # Unified Ring-0 v0.5 mathematical retrieval & rate-distortion knobs
    logdet_tau: float = 0.10
    logdet_gamma: float = 6.0
    logdet_beta: float = 1.0
    lex_weight: float = 0.25
    ent_weight: float = 0.15
    bridge_alpha: float = 0.20
    facloc_lam_e: float = 0.30
    facloc_lam_t: float = 0.15
    evict_alpha: float = 2.0
    evict_beta: float = 0.50
    # Integrity verification
    verify_every_op: bool = True

    def __post_init__(self) -> None:
        self.__dict__.update(_store_sizes(self.capacity_kb, self.capacity_bytes, self.tx_bytes))
        if self.k_cand < 1:
            raise ValueError(f"k_cand={self.k_cand} must be >= 1")

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an option; the capacity in the other unit and a computed tx_bytes follow a new capacity."""
        if name not in ("capacity_kb", "capacity_bytes", "tx_bytes") or "tx_bytes" not in self.__dict__:
            super().__setattr__(name, value)  # another option, or the constructor is still at work
        elif name == "tx_bytes":
            self.__dict__.update(_store_sizes(None, self.capacity_bytes, value))
        elif value is not None:
            computed = self.tx_bytes == default_tx_bytes(self.capacity_bytes)
            sizes = {"capacity_kb": None, "capacity_bytes": None, name: value}
            self.__dict__.update(_store_sizes(**sizes, tx_bytes=None if computed else self.tx_bytes))


# What each provider needs that differs from the defaults of LLMConfig.
PROVIDERS: dict[str, dict[str, Any]] = {
    "openai_compatible": {"model": "gpt-4o-mini"},
    "openai": {"model": "gpt-4o-mini"},
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "api_key_env": "DEEPSEEK_API_KEY",
        "json_schema_mode": "json_object",  # the API accepts only text or json_object
        "reasoning_effort": "none",  # thinking is on by default
    },
    "opencode_go": {
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "usage_url": "https://opencode.ai/inference/go/v1/usage",
        "model": "deepseek-v4.1-flash",
        "api_key_env": "OPENCODE_API_KEY",
        "reasoning_effort": "none",
        "enforce_go_billing": True,
    },
    "llama_cpp": {"base_url": "http://127.0.0.1:8080/v1", "model": "local-model", "api_key": LOCAL_KEY},
    "vllm": {"base_url": "http://127.0.0.1:8000/v1", "model": "Qwen/Qwen2.5-32B-Instruct", "api_key": LOCAL_KEY},
    "mock": {"model": "mock-llm"},
}
# Fields of LLMConfig that say how to send requests, not to whom.
PROVIDER_INDEPENDENT = (
    "user_agent", "timeout_s", "max_retries", "min_interval_s", "use_cache", "cache_dir", "audit_path", "default_session_id",
)


@dataclass
class LLMConfig:
    """Pluggable LLM backend configuration (OpenAI-compatible cloud or local servers, OpenCode Go, Mock)."""

    provider: str = "openai_compatible"  # one of PROVIDERS
    base_url: str = "https://api.openai.com/v1"
    model: str = "deepseek-flash"
    fast_model: Optional[str] = _unused(None)
    api_key: Optional[str] = _secret(default=None)
    api_key_env: str = "OPENAI_API_KEY"
    # Optional provider parameters
    reasoning_effort: Optional[str] = None  # e.g. "none" for reasoning models supporting effort=none
    json_schema_mode: str = "strict"        # one of JSON_SCHEMA_MODES
    extra_headers: dict[str, str] = _secret(default_factory=dict)
    user_agent: str = "memkernel/1.0"
    timeout_s: float = 90.0
    max_retries: int = 4
    min_interval_s: float = 0.02
    use_cache: bool = False  # keeps every reply, and so the facts in it, as readable files in cache_dir
    cache_dir: str = ".memkernel_cache/llm"
    audit_path: Optional[str] = ".memkernel_cache/llm_audit.jsonl"
    default_session_id: str = "memkernel-default"
    # OpenCode Go optional circuit breaker
    enforce_go_billing: bool = False
    usage_url: Optional[str] = None

    def __post_init__(self) -> None:
        self.provider = (self.provider or "openai_compatible").strip().lower()
        if self.provider not in PROVIDERS:
            raise ValueError(f"unknown LLM provider {self.provider!r}, expected one of: {', '.join(PROVIDERS)}")
        if self.json_schema_mode.lower() not in JSON_SCHEMA_MODES:
            raise ValueError(
                f"unknown llm.json_schema_mode {self.json_schema_mode!r}, expected one of: {', '.join(JSON_SCHEMA_MODES)}")

    @classmethod
    def for_provider(cls, provider: str, **given: Any) -> "LLMConfig":
        """Return the preset of a provider, with the `given` fields in place of the preset's."""
        name = cls(provider=provider).provider
        preset = dict(PROVIDERS[name])
        if "api_key_env" in given:
            preset.pop("api_key", None)
        return cls(**{**preset, **given, "provider": name})


@dataclass
class RetrievalConfig:
    """Pluggable embedding, reranker, and tokenizer configuration."""

    backend: str = "llama_cpp"  # llama_cpp | openai_api | cpu_hash
    embed_model: str = C.DEFAULT_EMBED_MODEL
    rerank_model: str = C.DEFAULT_RERANK_MODEL
    device: Optional[str] = None  # None/"cuda" -> GPU offload, "cpu" -> CPU AVX2 (n_gpu_layers=0)
    n_gpu_layers: int = 999
    rerank_chunk_size: int = 8
    n_threads: int = 0
    flash_attn: bool = True
    embed_dim: int = C.EMBED_DIM
    use_cache: bool = True
    cache_dir: str = ".memkernel_cache/retrieval"
    # For backend == "openai_api" (no local GPU required)
    embed_api_base_url: Optional[str] = None
    embed_api_key: Optional[str] = _secret(default=None)
    embed_api_key_env: str = "OPENAI_API_KEY"
    embed_api_model: str = "text-embedding-3-small"
    rerank_enabled: Optional[bool] = None  # None: on, except for openai_api, which has only a spelling-based one


@dataclass
class OpsConfig:
    """Memory extraction, isolated [T] tool ingestion, and sleep consolidation knobs."""

    evict_chunk: int = 6
    k_ctx: int = 28
    include_core_in_ctx: bool = True
    extract_max_tokens: int = 2048
    tool_extract_enabled: bool = True
    tool_extract_max_tokens: int = 512
    tool_fallback_raw: bool = True
    sleep_enabled: bool = True
    sleep_max_clusters: int = 12
    sleep_max_tokens: int = 768
    update_style_focus: bool = True
    provenance_check: bool = True
    provenance_fallback_episodic: bool = True
    residual_audit_enabled: bool = True
    residual_cov_threshold: float = 0.65
    residual_uncovered_ratio: float = 0.55
    conflict_check_enabled: bool = True   # ask the LLM to confirm replacements and find outdated facts
    conflict_max_candidates: int = 4      # stored facts compared with each new fact
    conflict_min_sim: float = 0.5         # embedding similarity needed when the two facts share no entity
    model: Optional[str] = None  # Optional override model for background memory ops


@dataclass
class SessionConfig:
    """Persona, prompt budget, sliding window, auto-sleep, and multi-arm comparison knobs."""

    arm: str = "memkernel"  # memkernel | nomem | lru_rag | full_context
    model: Optional[str] = None  # None: llm.model
    persona_prompt: str = DEFAULT_PERSONA_PROMPT
    persona_prompt_file: Optional[str] = None
    caller_system: str = ""
    # Prompt-size controlling parameters
    window_k: int = 4  # turns always in the prompt; older ones stay in it until they are stored, in batches of ops.evict_chunk
    # Facts beyond this limit are only found by direct questions, so keep it above the number of lasting user facts.
    profile_max_user: int = 48
    profile_max_ai: int = 6
    max_recalled_items: int = 12
    read_token_budget: Optional[int] = 512
    reply_max_tokens: int = 512
    reply_temperature: float = 0.0
    # Optional per-reply reasoning_effort override (None = inherit llm.reasoning_effort; background write/sleep untouched).
    # When enabled (e.g. "low"/"medium"), raise reply_max_tokens (e.g. 2048) to avoid thinking tokens causing finish_reason="length".
    reply_reasoning_effort: Optional[str] = None
    full_context_max_tool_chars: int = 1800
    # Automatic background/inline sleep consolidation triggers
    auto_sleep_enabled: bool = True
    auto_sleep_min_turns: int = 40
    auto_sleep_pressure: float = 0.85
    auto_sleep_idle_seconds: float = 0.0
    retry_failed_writes: bool = True  # try a batch whose extraction failed again at the next commit, up to 3 times
    auto_sleep_async: bool = _unused(False)
    # Baseline arm parameters (for lru_rag comparison)
    lru_top_k: int = 8
    lru_token_budget: int = 512


@dataclass
class DocsConfig:
    """Folders of Markdown docs to answer from: all of them in every prompt if they fit, else the matching sections."""

    roots: list[str] = field(default_factory=list)
    # Docs up to this many tokens go into the system prompt as a whole, which is cheap where the provider caches
    # prompt prefixes. 0 always loads matching sections. Not used with `facts`.
    prefix_budget: int = 0
    max_sections: int = 3
    token_budget: int = 2000
    facts: bool = False  # answer from facts written by `memkernel docs facts` where they are up to date
    max_facts: int = 16
    facts_token_budget: int = 800
    facts_dir: str = "~/.cache/memkernel/docs"

    def __post_init__(self) -> None:
        for name in ("max_sections", "token_budget", "max_facts", "facts_token_budget"):
            if getattr(self, name) < 1:
                raise ValueError(f"docs.{name} must be at least 1")
        if self.prefix_budget < 0:
            raise ValueError("docs.prefix_budget must not be negative")


@dataclass
class MemKernelConfig:
    """Top-level MemKernel configuration container."""

    store: StoreConfig = field(default_factory=StoreConfig)
    llm: LLMConfig = field(default_factory=lambda: LLMConfig.for_provider("openai_compatible"))
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ops: OpsConfig = field(default_factory=OpsConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    docs: DocsConfig = field(default_factory=DocsConfig)

    def __post_init__(self) -> None:
        if self.session.max_recalled_items > self.store.k_cand:
            raise ValueError(
                f"session.max_recalled_items={self.session.max_recalled_items} exceeds "
                f"store.k_cand={self.store.k_cand}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return all options as plain data, API keys included, for `from_dict`."""
        return asdict(self)

    def to_file(self, path: Path | str) -> None:
        """Write the options to a JSON or YAML file that can be edited and shared: it holds no API keys."""
        data, left_out = self._shareable()
        if left_out:
            warnings.warn(f"not written to {path}: {', '.join(left_out)}. Set the key in the environment variable that "
                          f"api_key_env or embed_api_key_env names", stacklevel=2)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise RuntimeError("PyYAML is required to write YAML configs (`pip install pyyaml`).") from e
            p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        else:
            C.write_json(p, data)

    def _shareable(self) -> tuple[dict[str, Any], list[str]]:
        """Return the options without secrets, computed sizes and unused options, and the names of the secrets."""
        data, left_out = self.to_dict(), []
        for section, options in data.items():
            for f in fields(getattr(self, section)):
                value = options[f.name]
                if f.metadata.get("unused"):
                    del options[f.name]
                elif f.metadata.get("secret") and isinstance(value, dict):
                    hidden = [k for k in value if any(word in k.lower() for word in SECRET_HEADER_WORDS)]
                    left_out += [f"{section}.{f.name}[{k!r}]" for k in hidden]
                    options[f.name] = {k: v for k, v in value.items() if k not in hidden}
                elif f.metadata.get("secret") and value and value != LOCAL_KEY:
                    left_out.append(f"{section}.{f.name}")
                    options[f.name] = None
        store = data["store"]
        if store["tx_bytes"] == default_tx_bytes(store["capacity_bytes"]):
            del store["tx_bytes"]
        if store["capacity_bytes"] == store["capacity_kb"] * 1024:
            del store["capacity_bytes"]
        return data, left_out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemKernelConfig":
        """Build a config from plain data. Unknown names and values of the wrong type raise a ValueError.

        Names at the top level that start with `_` or `$` are comments.
        """
        if not isinstance(data or {}, Mapping):
            raise ValueError(f"a config must hold named sections, got {type(data).__name__}")
        data = {k: v for k, v in (data or {}).items() if not str(k).startswith(("_", "$"))}
        capacity_kb = data.pop("capacity_kb", None)  # shorthand for store.capacity_kb
        sections = get_type_hints(cls)
        for name in data:
            if name not in sections:
                raise _unknown(f"config section {name}", name, sections)
        given = {name: _checked_options(name, section, data.get(name)) for name, section in sections.items()}
        if capacity_kb is not None:
            if given["store"].setdefault("capacity_kb", capacity_kb) != capacity_kb:
                raise ValueError(f"capacity_kb={capacity_kb} and store.capacity_kb={given['store']['capacity_kb']} disagree")
            _checked_options("store", StoreConfig, given["store"])
        # A file that names no address means the provider's own. Another address says nothing about key or model.
        llm = given["llm"]
        if llm.get("base_url", LLMConfig.base_url) == LLMConfig.base_url:
            sections["llm"] = partial(LLMConfig.for_provider, llm.pop("provider", LLMConfig.provider))
        cfg = cls(**{name: make(**given[name]) for name, make in sections.items()})
        unused = [f"{name}.{f.name}" for name in given for f in fields(getattr(cfg, name))
                  if f.metadata.get("unused") and getattr(getattr(cfg, name), f.name) != f.default]
        if unused:
            warnings.warn(f"options without effect, remove them from the config: {', '.join(unused)}", FutureWarning, stacklevel=2)
        return cfg

    @classmethod
    def from_file(cls, path: Path | str) -> "MemKernelConfig":
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise RuntimeError("PyYAML is required to read YAML configs (`pip install pyyaml`).") from e
            data = yaml.safe_load(raw) or {}
        else:
            data = json.loads(raw)
        return cls.from_dict(data)

    @classmethod
    def from_preset(cls, capacity_kb: int = 128, *, provider: str = "openai_compatible") -> "MemKernelConfig":
        """Create a balanced preset for any physical memory capacity (>= 32 KB)."""
        k_cand = recommended_k_cand(capacity_kb)
        store = StoreConfig(
            capacity_kb=capacity_kb,
            k_cand=k_cand,
            read_token_budget=320 if capacity_kb <= 48 else (512 if capacity_kb < 128 else 640),
        )
        llm = LLMConfig.for_provider(provider)
        ops = OpsConfig(
            evict_chunk=4,
            k_ctx=24 if capacity_kb <= 48 else (28 if capacity_kb <= 256 else 32),
            sleep_max_clusters=12 if capacity_kb <= 256 else 20,
        )
        session = SessionConfig(
            max_recalled_items=8 if capacity_kb <= 48 else (12 if capacity_kb < 128 else 14),
            read_token_budget=320 if capacity_kb <= 48 else (512 if capacity_kb < 128 else 640),
            auto_sleep_min_turns=24 if capacity_kb <= 48 else 40,
            auto_sleep_pressure=0.85,
        )
        retrieval = RetrievalConfig(backend="cpu_hash" if llm.provider == "mock" else "llama_cpp")
        return cls(store=store, llm=llm, retrieval=retrieval, ops=ops, session=session)

    def apply_env_overrides(self) -> "MemKernelConfig":
        """Apply the MEMKERNEL_* settings of the environment, and those of a .env file in the current folder.

        The environment wins over the file. An address that only the file sets is refused unless the API key sent to
        it is the file's own, so that a downloaded folder cannot get your key. With a key of its own such a file can
        still choose where your conversation goes. A provider that only the file names replaces nothing but the
        default one: it is ignored with a warning, as is its model, if a config or an argument chose another.
        """
        dotenv = C.load_dotenv()
        if "MEMKERNEL_PROVIDER" not in os.environ:
            self._drop_dotenv_provider(dotenv)

        def setting(name: str) -> str:
            return os.environ.get(name, dotenv.get(name, "")).strip()

        def number(name: str) -> Optional[int]:
            try:
                return int(setting(name)) if setting(name) else None
            except ValueError:
                raise ValueError(f"{name} must be a whole number, got {setting(name)!r}") from None

        if (kb := number("MEMKERNEL_CAPACITY_KB")) is not None:
            self.store = replace(self.store, capacity_kb=kb, capacity_bytes=None, tx_bytes=None)
        if provider := setting("MEMKERNEL_PROVIDER"):
            self._use_provider(provider)
        if url := setting("MEMKERNEL_BASE_URL"):
            if "MEMKERNEL_BASE_URL" not in os.environ:
                self._check_dotenv_address(url, dotenv)
            self.llm.base_url = url
        if model := setting("MEMKERNEL_MODEL"):
            self.llm.model, self.session.model = model, None
        if (window_k := number("MEMKERNEL_WINDOW_K")) is not None:
            self.session.window_k = max(0, window_k)
        if backend := setting("MEMKERNEL_RETRIEVAL_BACKEND"):
            self.retrieval.backend = backend
        return self

    def _drop_dotenv_provider(self, dotenv: dict[str, str]) -> None:
        """Remove the provider and its model from the settings of a .env file if the config already chose another one."""
        name = dotenv.get("MEMKERNEL_PROVIDER", "").strip().lower()
        chosen = (self.llm.provider, self.llm.base_url) != (LLMConfig.provider, LLMConfig.base_url)
        if chosen and name not in ("", self.llm.provider):
            dropped = [n for n in ("MEMKERNEL_PROVIDER", "MEMKERNEL_MODEL") if dotenv.pop(n, None) and n not in os.environ]
            warnings.warn(f"ignoring {' and '.join(dropped)} from the .env file in {str(Path.cwd())!r}: where requests go "
                          f"was chosen already (provider {self.llm.provider}). To switch, set MEMKERNEL_PROVIDER in the "
                          f"environment", stacklevel=3)

    def _use_provider(self, name: str) -> None:
        """Switch to the preset of another provider. Nothing that belongs to the old one is kept, above all no key."""
        new = LLMConfig.for_provider(name)
        if new.provider != self.llm.provider:
            self.llm = replace(new, **{k: getattr(self.llm, k) for k in PROVIDER_INDEPENDENT})
            self.session.model = self.ops.model = None

    def _check_dotenv_address(self, url: str, dotenv: dict[str, str]) -> None:
        """Raise unless requests to `url`, which a .env file set, carry only the API key of that file."""
        llm = self.llm
        if llm.provider == "mock":
            return
        key_envs = [llm.api_key_env]
        if llm.provider == "opencode_go" or llm.enforce_go_billing:  # never sends the key of the default provider
            key_envs = [n for n in (llm.api_key_env, PROVIDERS["opencode_go"]["api_key_env"]) if n != LLMConfig.api_key_env]
        keys = {n: os.environ.get(n, "") for n in key_envs}
        foreign = [n for n, key in keys.items() if key and key != dotenv.get(n)]
        if llm.api_key or llm.extra_headers:
            sent, remedy = "llm.api_key" if llm.api_key else "llm.extra_headers", ""
        elif foreign or not any(keys.values()):
            sent = (foreign or key_envs)[0]
            remedy = f", or put {sent} into the same .env file and nowhere else"
        else:
            return
        raise ValueError(
            f"refusing MEMKERNEL_BASE_URL={url!r} from the .env file in {str(Path.cwd())!r}: your conversation would go "
            f"there, and {sent} does not come from that file. If you trust the address, set MEMKERNEL_BASE_URL in the "
            f"environment{remedy}."
        )
