"""Tests for unified MemKernelConfig (configurable capacities, presets, JSON roundtrip, env overrides)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from memkernel import _native, config
from memkernel.config import MemKernelConfig, StoreConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_capacity_scaling_and_min_bound():
    for kb in (32, 64, 128, 256, 512, 1024, 4096):
        sc = StoreConfig(capacity_kb=kb)
        assert sc.capacity_bytes == kb * 1024
        assert sc.tx_bytes is not None and sc.tx_bytes >= 2816

    with pytest.raises(ValueError):
        StoreConfig(capacity_kb=16)


def test_presets_and_json_roundtrip(tmp_path: Path):
    for prov in ("openai_compatible", "deepseek", "llama_cpp", "vllm", "opencode_go", "mock"):
        cfg = MemKernelConfig.from_preset(256, provider=prov)
        assert cfg.store.capacity_kb == 256
        out = tmp_path / f"{prov}.json"
        cfg.to_file(out)
        loaded = MemKernelConfig.from_file(out)
        assert loaded.store.capacity_kb == 256
        assert loaded.llm.provider == prov
        assert loaded.session.window_k == cfg.session.window_k


def test_repo_config_presets_load_cleanly():
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    files = sorted(cfg_dir.glob("*.json"))
    assert len(files) >= 4
    for f in files:
        cfg = MemKernelConfig.from_file(f)
        assert cfg.store.capacity_kb >= 32


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MEMKERNEL_CAPACITY_KB", "512")
    monkeypatch.setenv("MEMKERNEL_MODEL", "custom-local-70b")
    monkeypatch.setenv("MEMKERNEL_WINDOW_K", "6")
    monkeypatch.setenv("MEMKERNEL_RETRIEVAL_BACKEND", "cpu_hash")
    cfg = MemKernelConfig.from_preset(128).apply_env_overrides()
    assert cfg.store.capacity_kb == 512
    assert cfg.llm.model == "custom-local-70b"
    assert cfg.session.window_k == 6
    assert cfg.retrieval.backend == "cpu_hash"


def test_deepseek_settings_match_what_its_api_accepts():
    root = Path(__file__).resolve().parents[1]
    for cfg in (MemKernelConfig.from_preset(128, provider="deepseek"), MemKernelConfig.from_file(root / "configs/default_128kb.json")):
        assert cfg.llm.base_url == "https://api.deepseek.com/v1"
        assert cfg.llm.model == "deepseek-flash"  # deepseek-chat was retired on 2026-07-24
        assert cfg.llm.json_schema_mode == "json_object"  # json_schema is not supported
        assert cfg.llm.reasoning_effort == "none"


@pytest.mark.parametrize("name", ["StoreConfig", "OpsConfig", "SessionConfig", "LLMConfig"])
def test_python_and_native_defaults_agree(name: str):
    """Each default is written down in Python and in C++; a change must reach both."""
    # tx_bytes 0 means "computed" in C++; only the Python client caches by default.
    known_differences = {"StoreConfig": {"tx_bytes"}, "LLMConfig": {"use_cache"}}.get(name, set())
    py, native = getattr(config, name)(), getattr(_native, name)()
    shared = [f.name for f in dataclasses.fields(py) if hasattr(native, f.name) and f.name not in known_differences]
    assert len(shared) >= 10
    for key in shared:
        assert (getattr(native, key) or None) == pytest.approx(getattr(py, key) or None), key


def test_default_config_replies_tersely_but_keeps_warnings():
    session = MemKernelConfig.from_file(CONFIGS / "default_128kb.json").session
    assert "At most 3 short sentences" in session.persona_prompt
    assert "Always keep warnings, risks and the user's own rules, limits and health facts" in session.persona_prompt
    assert session.profile_max_user == 48


KNOWN_PROVIDERS = ("openai_compatible", "openai", "deepseek", "llama_cpp", "vllm", "opencode_go", "mock")


@pytest.mark.parametrize("make", [
    lambda: MemKernelConfig.from_preset(128, provider="lama_cpp"),
    lambda: MemKernelConfig.from_dict({"llm": {"provider": "lama_cpp"}}),
    lambda: config.LLMConfig(provider="lama_cpp"),
], ids=["preset", "file", "class"])
def test_unknown_provider_is_refused_with_the_valid_names(make):
    with pytest.raises(ValueError, match="lama_cpp") as e:
        make()
    assert all(name in str(e.value) for name in KNOWN_PROVIDERS)


@pytest.mark.parametrize("name", KNOWN_PROVIDERS)
def test_provider_means_the_same_in_preset_environment_and_file(name: str, monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    want = MemKernelConfig.from_preset(128, provider=name).llm
    assert MemKernelConfig.from_dict({"llm": {"provider": name}}).llm == want
    monkeypatch.setenv("MEMKERNEL_PROVIDER", name)
    start = "deepseek" if name != "deepseek" else "opencode_go"
    cfg = MemKernelConfig.from_preset(128, provider=start)
    cfg.llm.extra_headers, cfg.llm.timeout_s = {"X-Auth": "key of the other provider"}, 7.0
    cfg.ops.model = cfg.session.model = "model of the other provider"
    cfg.apply_env_overrides()
    assert cfg.llm == dataclasses.replace(want, timeout_s=7.0)
    assert cfg.ops.model is None and cfg.session.model is None


def test_naming_the_current_provider_keeps_the_address_of_the_file(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMKERNEL_PROVIDER", "openai_compatible")
    cfg = MemKernelConfig.from_file(CONFIGS / "default_128kb.json").apply_env_overrides()
    assert cfg.llm.base_url == "https://api.deepseek.com/v1" and cfg.llm.api_key_env == "DEEPSEEK_API_KEY"


@pytest.mark.parametrize("cfg", [
    MemKernelConfig(), MemKernelConfig.from_preset(128), MemKernelConfig.from_dict({}),
    MemKernelConfig.from_dict({"llm": {"base_url": "https://api.openai.com/v1"}}),
])
def test_default_model_exists_at_the_default_address(cfg):
    assert cfg.llm.base_url == "https://api.openai.com/v1" and cfg.llm.model.startswith("gpt-")


def test_own_key_variable_is_used_for_a_local_server():
    llm = MemKernelConfig.from_dict({"llm": {"provider": "vllm", "api_key_env": "VLLM_KEY"}}).llm
    assert llm.api_key is None and llm.api_key_env == "VLLM_KEY" and "127.0.0.1" in llm.base_url


@pytest.mark.parametrize("name", ["MEMKERNEL_CAPACITY_KB", "MEMKERNEL_WINDOW_K"])
def test_a_bad_number_in_the_environment_is_named(name: str, monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(name, "many")
    with pytest.raises(ValueError, match=f"{name}.*many"):
        MemKernelConfig().apply_env_overrides()
