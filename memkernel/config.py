"""Unified configuration system for MemKernel (configurable byte budget, pluggable LLMs, persona, prompt & sleep knobs)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Optional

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


DEFAULT_PERSONA_PROMPT = (
    "You are a helpful, direct, natural assistant for both everyday conversation and software engineering."
)


@dataclass
class StoreConfig:
    """Configurable fixed-byte 5-zone semantic paging store configuration."""

    capacity_kb: int = 128
    capacity_bytes: Optional[int] = None
    page_tokens: int = 16
    dim: int = C.EMBED_DIM
    tx_bytes: Optional[int] = None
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
    m_dense: int = 24
    k_cand: int = 24
    k_one_hop_reserve: int = 6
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
        if self.capacity_bytes is None:
            self.capacity_bytes = int(self.capacity_kb) * 1024
        else:
            self.capacity_bytes = int(self.capacity_bytes)
            self.capacity_kb = self.capacity_bytes // 1024
        if self.capacity_bytes < C.MIN_CAPACITY_BYTES:
            raise ValueError(
                f"capacity_bytes={self.capacity_bytes} below minimum supported budget "
                f"{C.MIN_CAPACITY_BYTES} (32 KB)"
            )
        if self.tx_bytes is None:
            self.tx_bytes = default_tx_bytes(self.capacity_bytes)
        if self.k_cand < 1:
            raise ValueError(f"k_cand={self.k_cand} must be >= 1")
        if self.k_one_hop_reserve < 0 or (self.k_cand > 1 and self.k_one_hop_reserve >= self.k_cand):
            raise ValueError(
                f"k_one_hop_reserve={self.k_one_hop_reserve} must be in [0, k_cand-1] "
                f"(k_cand={self.k_cand}); scale k_one_hop_reserve with k_cand so 1-hop cannot crowd out dense recall."
            )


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
        "fast_model": "deepseek-v4.1-flash-fast",
        "api_key_env": "OPENCODE_API_KEY",
        "reasoning_effort": "none",
        "enforce_go_billing": True,
    },
    "llama_cpp": {"base_url": "http://127.0.0.1:8080/v1", "model": "local-model", "api_key": "EMPTY"},
    "vllm": {"base_url": "http://127.0.0.1:8000/v1", "model": "Qwen/Qwen2.5-32B-Instruct", "api_key": "EMPTY"},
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
    fast_model: Optional[str] = None
    api_key: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    # Optional provider parameters
    reasoning_effort: Optional[str] = None  # e.g. "none" for reasoning models supporting effort=none
    json_schema_mode: str = "strict"        # strict | json_object | prompt
    extra_headers: dict[str, str] = field(default_factory=dict)
    user_agent: str = "memkernel/1.0"
    timeout_s: float = 90.0
    max_retries: int = 4
    min_interval_s: float = 0.02
    use_cache: bool = True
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
    embed_api_key: Optional[str] = None
    embed_api_key_env: str = "OPENAI_API_KEY"
    embed_api_model: str = "text-embedding-3-small"
    rerank_enabled: bool = True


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
    model: Optional[str] = None
    persona_prompt: str = DEFAULT_PERSONA_PROMPT
    persona_prompt_file: Optional[str] = None
    caller_system: str = ""
    # Prompt-size controlling parameters
    window_k: int = 4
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
    auto_sleep_async: bool = False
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
        return asdict(self)

    def to_file(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise RuntimeError("PyYAML is required to write YAML configs (`pip install pyyaml`).") from e
            p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
        else:
            C.write_json(p, self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemKernelConfig":
        data = dict(data or {})
        store_d = dict(data.get("store") or {})
        # Allow top-level shorthand capacity_kb
        if "capacity_kb" in data and "capacity_kb" not in store_d and "capacity_bytes" not in store_d:
            store_d["capacity_kb"] = data["capacity_kb"]
        llm_d = dict(data.get("llm") or {})
        # A file that names no address means the provider's own. Another address says nothing about key or model.
        own_address = llm_d.get("base_url", LLMConfig.base_url) == LLMConfig.base_url
        make_llm = partial(LLMConfig.for_provider, llm_d.pop("provider", LLMConfig.provider)) if own_address else LLMConfig
        return cls(
            store=StoreConfig(**store_d),
            llm=make_llm(**llm_d),
            retrieval=RetrievalConfig(**dict(data.get("retrieval") or {})),
            ops=OpsConfig(**dict(data.get("ops") or {})),
            session=SessionConfig(**dict(data.get("session") or {})),
            docs=DocsConfig(**dict(data.get("docs") or {})),
        )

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
            m_dense=k_cand,
            k_cand=k_cand,
            k_one_hop_reserve=4 if capacity_kb <= 48 else (6 if capacity_kb < 128 else 8),
            read_token_budget=320 if capacity_kb <= 48 else (512 if capacity_kb < 128 else 640),
        )
        llm = LLMConfig.for_provider(provider)
        ops = OpsConfig(
            evict_chunk=4,
            k_ctx=24 if capacity_kb <= 48 else (28 if capacity_kb <= 256 else 32),
            sleep_max_clusters=12 if capacity_kb <= 256 else 20,
        )
        session = SessionConfig(
            model=llm.model,
            max_recalled_items=8 if capacity_kb <= 48 else (12 if capacity_kb < 128 else 14),
            read_token_budget=320 if capacity_kb <= 48 else (512 if capacity_kb < 128 else 640),
            auto_sleep_min_turns=24 if capacity_kb <= 48 else 40,
            auto_sleep_pressure=0.85,
        )
        retrieval = RetrievalConfig(backend="cpu_hash" if provider == "mock" else "llama_cpp")
        return cls(store=store, llm=llm, retrieval=retrieval, ops=ops, session=session)

    def apply_env_overrides(self) -> "MemKernelConfig":
        """Apply the MEMKERNEL_* settings of the environment, and those of a .env file in the current folder.

        The environment wins over the file. An address that only the file sets is refused unless the API key sent to
        it is the file's own, so that a downloaded folder cannot redirect your key or your conversation.
        """
        dotenv = C.load_dotenv()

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
        go = llm.provider == "opencode_go" or llm.enforce_go_billing  # its client reads no other variable
        key_env = PROVIDERS["opencode_go"]["api_key_env"] if go else llm.api_key_env
        own_key = dotenv.get(key_env)
        if llm.api_key or llm.extra_headers:
            sent, remedy = "llm.api_key" if llm.api_key else "llm.extra_headers", ""
        elif not own_key or os.environ.get(key_env) != own_key:
            sent, remedy = key_env, f", or put {key_env} into the same .env file and nowhere else"
        else:
            return
        raise ValueError(
            f"refusing MEMKERNEL_BASE_URL={url!r} from the .env file in {str(Path.cwd())!r}: your conversation would go "
            f"there, and {sent} does not come from that file. If you trust the address, set MEMKERNEL_BASE_URL in the "
            f"environment{remedy}."
        )
