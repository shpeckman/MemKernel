"""Tests for unified MemKernelConfig (configurable capacities, presets, JSON roundtrip, env overrides)."""
from __future__ import annotations

import copy
import dataclasses
import json
import re
import warnings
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
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = MemKernelConfig.from_file(f)
        written = json.loads(f.read_text(encoding="utf-8"))
        for section, values in written.items():
            assert {k: getattr(getattr(cfg, section), k) for k in values} == values, (f.name, section)
        assert MemKernelConfig.from_dict(cfg.to_dict()) == cfg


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
    # tx_bytes 0 means "computed" in C++.
    known_differences = {"StoreConfig": {"tx_bytes"}}.get(name, set())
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


@pytest.mark.parametrize("data, named", [
    ({"sesion": {"window_k": 9}}, "sesion.*session"),
    ({"session": {"windowk": 9}}, r"session\.windowk.*window_k"),
    ({"session": {"window_k": "4"}}, r"session\.window_k"),
    ({"session": {"window_k": True}}, r"session\.window_k"),
    ({"session": {"window_k": 4.5}}, r"session\.window_k"),
    ({"session": {"window_k": None}}, r"session\.window_k"),
    ({"session": {"auto_sleep_enabled": "false"}}, r"session\.auto_sleep_enabled"),
    ({"store": {"use_reranker": "false"}}, r"store\.use_reranker"),
    ({"store": {"use_reranker": 0}}, r"store\.use_reranker"),
    ({"store": {"tau_rel": "0.1"}}, r"store\.tau_rel"),
    ({"ops": {"provenance_check": "false"}}, r"ops\.provenance_check"),
    ({"docs": {"roots": "docs"}}, r"docs\.roots"),
    ({"docs": {"roots": [1]}}, r"docs\.roots"),
    ({"llm": {"extra_headers": {"X": 1}}}, r"llm\.extra_headers"),
    ({"llm": {"json_schema_mode": "jsonobject"}}, "jsonobject.*strict.*json_object.*prompt"),
    ({"llm": ["model"]}, "llm"),
    (["llm"], "config"),
    ({"capacity_kb": "128"}, "capacity_kb"),
    ({"capacity_kb": 64, "store": {"capacity_kb": 128}}, "capacity_kb"),
], ids=str)
def test_mistakes_in_a_config_are_named(data, named: str):
    with pytest.raises(ValueError, match=named):
        MemKernelConfig.from_dict(data)


def test_a_rejected_key_is_not_printed():
    for section, name in (("llm", "api_key"), ("retrieval", "embed_api_key")):
        with pytest.raises(ValueError, match=f"{section}.{name}") as e:
            MemKernelConfig.from_dict({section: {name: ["sk-FAKE"]}})
        assert "sk-FAKE" not in str(e.value)


def test_correct_but_unusual_values_are_accepted():
    cfg = MemKernelConfig.from_dict({
        "_comment": "mine", "$schema": "x", "capacity_kb": 64, "llm": None, "docs": {"roots": ("a", "b")},
        "store": {"tau_rel": 0}, "session": {"model": None, "read_token_budget": None},
    })
    assert cfg.store.capacity_bytes == 65536 and cfg.store.tau_rel == 0 and cfg.docs.roots == ("a", "b")
    assert MemKernelConfig.from_dict({}) == MemKernelConfig() and MemKernelConfig.from_dict(None) == MemKernelConfig()


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_capacity_and_model_can_be_edited_in_a_saved_config(suffix: str, tmp_path: Path):
    if suffix == ".yaml":
        pytest.importorskip("yaml")
    path = tmp_path / f"c{suffix}"
    MemKernelConfig.from_preset(128, provider="deepseek").to_file(path)
    text = path.read_text(encoding="utf-8")
    assert "capacity_bytes" not in text and "tx_bytes" not in text
    for old, new in ((r'(capacity_kb"?: )128', r"\g<1>512"), ("deepseek-flash", "new-model")):
        text, n = re.subn(old, new, text)
        assert n == 1
    path.write_text(text, encoding="utf-8")
    cfg = MemKernelConfig.from_file(path)
    assert (cfg.store.capacity_kb, cfg.store.capacity_bytes, cfg.store.tx_bytes) == (512, 524288, 16384)
    assert (cfg.session.model or cfg.llm.model) == "new-model"


def test_chosen_byte_sizes_survive_a_saved_config(tmp_path: Path):
    cfg = MemKernelConfig(store=StoreConfig(capacity_bytes=100_001, tx_bytes=5000))
    cfg.to_file(tmp_path / "c.json")
    store = MemKernelConfig.from_file(tmp_path / "c.json").store
    assert store == cfg.store and (store.capacity_kb, store.capacity_bytes, store.tx_bytes) == (97, 100_001, 5000)


def test_capacity_in_kb_and_bytes_never_disagree():
    sc = StoreConfig()
    sc.capacity_kb = 512
    assert (sc.capacity_bytes, sc.tx_bytes) == (524288, 16384) and sc == StoreConfig(capacity_kb=512)
    sc.capacity_bytes = 65536
    assert (sc.capacity_kb, sc.tx_bytes) == (64, StoreConfig(capacity_kb=64).tx_bytes)
    sc = copy.deepcopy(sc)
    sc.tx_bytes = 9000
    sc.capacity_kb = 256
    assert (sc.capacity_bytes, sc.tx_bytes) == (262144, 9000)
    sc.tx_bytes = None
    assert sc == StoreConfig(capacity_kb=256)
    with pytest.raises(ValueError, match="32 KB"):
        sc.capacity_kb = 16
    assert sc == StoreConfig(capacity_kb=256)
    for wrong in (lambda: StoreConfig(capacity_kb=512, capacity_bytes=131072), lambda: dataclasses.replace(sc, capacity_kb=512)):
        with pytest.raises(ValueError, match="capacity_kb=512.*capacity_bytes=.*None"):
            wrong()
    assert dataclasses.replace(sc, capacity_kb=512, capacity_bytes=None, tx_bytes=None) == StoreConfig(capacity_kb=512)
    assert StoreConfig(capacity_bytes=524288).capacity_kb == 512


def test_changing_the_model_after_a_preset_takes_effect():
    from memkernel import MemKernelSession

    cfg = MemKernelConfig.from_preset(64, provider="mock")
    cfg.llm.model = "new-model"
    session = MemKernelSession.from_config(cfg)
    try:
        session.chat("hello")
        assert {c.get("model") for c in session.llm.calls} <= {"new-model", None} and session.llm.model == "new-model"
    finally:
        session.close()


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_to_file_leaves_keys_out(suffix: str, tmp_path: Path):
    if suffix == ".yaml":
        pytest.importorskip("yaml")
    cfg = MemKernelConfig.from_preset(128)
    cfg.llm.api_key, cfg.retrieval.embed_api_key = "sk-FAKE-1", "sk-FAKE-2"
    cfg.llm.extra_headers = {"Authorization": "sk-FAKE-3", "x-api-key": "sk-FAKE-4", "HTTP-Referer": "https://my.site"}
    path = tmp_path / f"c{suffix}"
    with pytest.warns(UserWarning, match=r"llm\.api_key.*retrieval\.embed_api_key"):
        cfg.to_file(path)
    text = path.read_text(encoding="utf-8")
    assert "sk-FAKE" not in text and "https://my.site" in text and "OPENAI_API_KEY" in text
    assert cfg.llm.api_key == "sk-FAKE-1" and len(cfg.llm.extra_headers) == 3  # the config itself is unchanged
    assert cfg.to_dict()["llm"]["api_key"] == "sk-FAKE-1"


def test_to_file_keeps_the_placeholder_of_local_servers(tmp_path: Path):
    """Without it, the loaded config would send OPENAI_API_KEY to the local server."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MemKernelConfig.from_preset(128, provider="vllm").to_file(tmp_path / "c.json")
    assert MemKernelConfig.from_file(tmp_path / "c.json").llm.api_key == "EMPTY"


UNUSED = {"store": {"m_dense": 7, "k_one_hop_reserve": 31}, "llm": {"fast_model": "m"}, "session": {"auto_sleep_async": True}}


def test_options_without_effect_are_not_offered(tmp_path: Path):
    for section, options in UNUSED.items():
        for name, value in options.items():
            with pytest.warns(FutureWarning, match=f"{section}.{name}"):  # an old file still loads
                cfg = MemKernelConfig.from_dict({section: {name: value}})
            assert getattr(getattr(cfg, section), name) == value
    MemKernelConfig.from_preset(128, provider="opencode_go").to_file(tmp_path / "c.json")
    for path in [tmp_path / "c.json", *CONFIGS.glob("*.json")]:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert not [n for s, options in UNUSED.items() for n in options if n in data.get(s, {})], path.name
    assert StoreConfig(k_cand=6).k_cand == 6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MemKernelConfig.from_dict(MemKernelConfig.from_preset(1024).to_dict())


def test_replies_are_kept_on_disk_only_on_request():
    assert config.LLMConfig().use_cache is False
    assert all(not MemKernelConfig.from_preset(128, provider=p).llm.use_cache for p in KNOWN_PROVIDERS)
