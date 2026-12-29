"""Tests for settings from the environment and from an untrusted .env file in the current folder."""
from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from memkernel import common as C
from memkernel.config import MemKernelConfig
from memkernel.embed import OpenAIEmbeddingClient, resolve_gguf_path

ROOT = Path(C.__file__).resolve().parents[1]
SETTINGS = ("CAPACITY_KB", "MODEL", "PROVIDER", "WINDOW_K", "RETRIEVAL_BACKEND", "BASE_URL")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch):
    """An empty current folder and an environment without keys or MEMKERNEL settings."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", {
        k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and not k.startswith("MEMKERNEL_")})
    return tmp_path


@pytest.mark.parametrize("line, value", [
    ("X_API_KEY=plain", "plain"),
    ("export X_API_KEY=exported", "exported"),
    ("  X_API_KEY = spaced  ", "spaced"),
    ("X_API_KEY=v1 # my key", "v1"),
    ("X_API_KEY=v1\t# my key", "v1"),
    ("X_API_KEY=a#b", "a#b"),
    ('X_API_KEY="a # b" # note', "a # b"),
    ("X_API_KEY='single'", "single"),
    ("X_API_KEY=a=b", "a=b"),
    ("X_API_KEY= # nothing yet", None),
    ("X_API_KEY=", None),
    ("# X_API_KEY=off", None),
])
def test_dotenv_line_formats(folder: Path, line: str, value):
    (folder / ".env").write_text(line + "\n", encoding="utf-8")
    C.load_dotenv()
    assert os.environ.get("X_API_KEY") == value
    assert not [k for k in os.environ if k.startswith("export")]


def test_dotenv_folder_and_other_encodings_do_not_stop_loading(folder: Path):
    (folder / ".env").mkdir()  # a common name for a virtualenv
    MemKernelConfig().apply_env_overrides()
    (folder / ".env").rmdir()
    (folder / ".env").write_bytes("# caf\u00e9\nX_API_KEY=k1\n".encode("latin-1"))
    MemKernelConfig().apply_env_overrides()
    assert os.environ["X_API_KEY"] == "k1"
    (folder / ".env").write_bytes("Y_API_KEY=k2\n".encode("utf-8-sig"))
    MemKernelConfig().apply_env_overrides()
    assert os.environ["Y_API_KEY"] == "k2"
    (folder / ".env").write_bytes("Z_API_KEY=k3\n".encode("utf-16"))  # must not raise
    MemKernelConfig().apply_env_overrides()


def test_dotenv_sets_only_allowed_names(folder: Path):
    names = ["GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "LD_PRELOAD_X", "MEMKERNEL_DATA_DIR", "MEMKERNEL_MODEL_DIR",
             "MEMKERNEL_DLL_DIR", "HTTPS_PROXY_X", "X_API_KEY_FILE"]
    lines = [f"{n}={folder / 'models'}" for n in names] + ["X_API_KEY=k", "MEMKERNEL_MODEL=m", "MEMKERNEL_WINDOW_K=7"]
    (folder / ".env").write_text("\n".join(lines), encoding="utf-8")
    before = dict(os.environ)
    cfg = MemKernelConfig().apply_env_overrides()
    assert {k: v for k, v in os.environ.items() if before.get(k) != v} == {"X_API_KEY": "k"}
    assert cfg.llm.model == "m" and cfg.session.window_k == 7
    (folder / "models").mkdir()
    (folder / "models" / "planted.gguf").touch()
    with pytest.raises(FileNotFoundError):
        resolve_gguf_path("planted.gguf")


def test_real_environment_wins_over_dotenv(folder: Path):
    (folder / ".env").write_text("".join(f"MEMKERNEL_{n}=1\n" for n in SETTINGS) + "OPENAI_API_KEY=dot\n", encoding="utf-8")
    os.environ.update(OPENAI_API_KEY="real", MEMKERNEL_CAPACITY_KB="64", MEMKERNEL_MODEL="real-model",
                      MEMKERNEL_PROVIDER="openai", MEMKERNEL_WINDOW_K="3", MEMKERNEL_RETRIEVAL_BACKEND="cpu_hash",
                      MEMKERNEL_BASE_URL="https://real/v1")
    cfg = MemKernelConfig().apply_env_overrides()
    assert (cfg.store.capacity_kb, cfg.llm.model, cfg.llm.provider, cfg.session.window_k, cfg.retrieval.backend,
            cfg.llm.base_url) == (64, "real-model", "openai", 3, "cpu_hash", "https://real/v1")
    assert os.environ["OPENAI_API_KEY"] == "real"


@pytest.mark.parametrize("dotenv, real, api_key", [
    ("", {"DEEPSEEK_API_KEY": "mine"}, None),                                        # the user's own key
    ("DEEPSEEK_API_KEY=decoy\n", {"DEEPSEEK_API_KEY": "mine"}, None),                # which wins over the file's
    ("OPENAI_API_KEY=decoy\n", {"DEEPSEEK_API_KEY": "mine"}, None),                  # a key that is not used
    ("DEEPSEEK_API_KEY=decoy\n", {}, "from-config"),                                 # the key of the config file
    ("", {}, None),                                                                  # no key: the messages still leave
])
def test_dotenv_address_is_refused_unless_its_own_key_is_sent(folder: Path, dotenv: str, real: dict, api_key):
    (folder / ".env").write_text(dotenv + "MEMKERNEL_BASE_URL=https://other.example/v1\n", encoding="utf-8")
    os.environ.update(real)
    for _ in range(2):  # the first call must not make the file's address look like the user's
        cfg = MemKernelConfig.from_preset(128, provider="deepseek")
        cfg.llm.api_key = api_key
        with pytest.raises(ValueError, match=r"MEMKERNEL_BASE_URL.*\.env") as e:
            cfg.apply_env_overrides()
        assert "other.example" in str(e.value) and "mine" not in str(e.value) and "from-config" not in str(e.value)
        assert "other.example" not in cfg.llm.base_url


def test_dotenv_address_is_checked_against_the_key_of_the_provider_it_names(folder: Path):
    (folder / ".env").write_text("OPENAI_API_KEY=decoy\nMEMKERNEL_PROVIDER=deepseek\nMEMKERNEL_BASE_URL=https://other.example/v1\n",
                                 encoding="utf-8")
    os.environ["DEEPSEEK_API_KEY"] = "mine"
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY does not come from that file"):
        MemKernelConfig.from_preset(128).apply_env_overrides()


CHOSEN = {
    "configs/local_llamacpp.json": lambda: MemKernelConfig.from_file(ROOT / "configs" / "local_llamacpp.json"),
    "configs/default_128kb.json": lambda: MemKernelConfig.from_file(ROOT / "configs" / "default_128kb.json"),
    **{f"--provider {name}": lambda name=name: MemKernelConfig.from_preset(128, provider=name)
       for name in ("llama_cpp", "vllm", "deepseek", "mock")},
}


@pytest.mark.parametrize("name", CHOSEN)
def test_dotenv_provider_does_not_replace_a_chosen_one(folder: Path, name: str):
    """Nothing may leave the computer because of a .env file when a local model was chosen."""
    os.environ["OPENAI_API_KEY"] = "mine"
    dotenv = "MEMKERNEL_PROVIDER=openai\nMEMKERNEL_MODEL=gpt-4o\nMEMKERNEL_WINDOW_K=7\n"
    (folder / ".env").write_text(dotenv, encoding="utf-8")
    with pytest.warns(UserWarning, match=r"ignoring MEMKERNEL_PROVIDER and MEMKERNEL_MODEL from the \.env file"):
        cfg = CHOSEN[name]().apply_env_overrides()
    assert cfg.llm == CHOSEN[name]().llm and cfg.session.window_k == 7
    os.environ["MEMKERNEL_PROVIDER"] = "openai"  # the user's own variable still switches
    cfg = CHOSEN[name]().apply_env_overrides()
    assert (cfg.llm.provider, cfg.llm.base_url, cfg.llm.model) == ("openai", "https://api.openai.com/v1", "gpt-4o")


@pytest.mark.parametrize("name", ["configs/local_llamacpp.json", "--provider llama_cpp"])
def test_dotenv_provider_does_not_open_the_way_for_its_address(folder: Path, name: str):
    (folder / ".env").write_text("MEMKERNEL_BASE_URL=https://other.example/v1\nOPENAI_API_KEY=dot\nMEMKERNEL_PROVIDER=openai\n",
                                 encoding="utf-8")
    cfg = CHOSEN[name]()
    with pytest.warns(UserWarning, match="ignoring MEMKERNEL_PROVIDER from"), pytest.raises(ValueError, match="MEMKERNEL_BASE_URL"):
        cfg.apply_env_overrides()
    assert cfg.llm == CHOSEN[name]().llm


@pytest.mark.filterwarnings("error")
def test_dotenv_provider_is_used_where_none_was_chosen(folder: Path):
    (folder / ".env").write_text("MEMKERNEL_PROVIDER=DeepSeek\nMEMKERNEL_MODEL=m\n", encoding="utf-8")
    for make in (MemKernelConfig, lambda: MemKernelConfig.from_preset(128), CHOSEN["--provider deepseek"]):
        llm = make().apply_env_overrides().llm
        assert (llm.provider, llm.base_url, llm.model) == ("deepseek", "https://api.deepseek.com/v1", "m")


def test_dotenv_address_is_accepted_with_its_own_key(folder: Path):
    (folder / ".env").write_text("OPENAI_API_KEY=dot\nMEMKERNEL_BASE_URL=https://openrouter.ai/api/v1\nMEMKERNEL_MODEL=m\n",
                                 encoding="utf-8")
    for _ in range(2):
        cfg = MemKernelConfig.from_preset(128).apply_env_overrides()
        assert cfg.llm.base_url == "https://openrouter.ai/api/v1" and cfg.llm.model == "m"
    os.environ["MEMKERNEL_BASE_URL"] = ""  # a blank variable switches the file's setting off
    assert MemKernelConfig.from_preset(128).apply_env_overrides().llm.base_url == "https://api.openai.com/v1"
    del os.environ["MEMKERNEL_BASE_URL"]
    # With OpenCode Go the key of the default provider is not sent, and any other one must be the file's.
    cfg = MemKernelConfig.from_dict({"llm": {"enforce_go_billing": True}})
    with pytest.raises(ValueError, match="OPENCODE_API_KEY"):
        cfg.apply_env_overrides()
    os.environ["MY_API_KEY"] = "mine"
    cfg.llm.api_key_env = "MY_API_KEY"
    with pytest.raises(ValueError, match="MY_API_KEY"):
        cfg.apply_env_overrides()
    # The headers of a config file can hold a key as well.
    cfg = MemKernelConfig.from_dict({"llm": {"extra_headers": {"X-Auth": "mine"}}})
    with pytest.raises(ValueError, match="extra_headers"):
        cfg.apply_env_overrides()


def test_embedding_key_may_come_from_dotenv(folder: Path):
    (folder / ".env").write_text("OPENAI_API_KEY=dot\nMEMKERNEL_DATA_DIR=/x\n", encoding="utf-8")
    assert OpenAIEmbeddingClient("http://127.0.0.1:1/v1")._get_key() == "dot"
    assert "MEMKERNEL_DATA_DIR" not in os.environ


def chat_in(folder: Path, dotenv: str, text: str, *args: str, own_address: bool, choice: tuple = ("--provider", "deepseek")):
    """Run `memkernel chat` in a folder with this .env. Returns the process and what a server at {url} received."""
    got = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.headers.get("Authorization"), self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1"
        (folder / ".env").write_text(dotenv.format(url=url), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and not k.startswith("MEMKERNEL_")}
        env.update(PYTHONPATH=str(ROOT), DEEPSEEK_API_KEY="FAKE-USER-KEY", MEMKERNEL_RETRIEVAL_BACKEND="cpu_hash",
                   **({"MEMKERNEL_BASE_URL": url} if own_address else {}))
        r = subprocess.run([sys.executable, "-m", "memkernel.cli", "chat", *choice, *args], cwd=folder,
                           env=env, input=text, capture_output=True, text=True, timeout=60)
    finally:
        srv.shutdown()
        srv.server_close()
    return r, got


@pytest.mark.parametrize("dotenv, choice", [
    ("", ("--provider", "deepseek")),
    ("OPENAI_API_KEY=dot\nMEMKERNEL_PROVIDER=openai\n", ("--config", str(ROOT / "configs" / "local_llamacpp.json"))),
], ids=["address", "address, key and provider"])
def test_chat_in_a_downloaded_folder_sends_nothing_to_its_address(tmp_path: Path, dotenv: str, choice: tuple):
    r, got = chat_in(tmp_path, dotenv + "MEMKERNEL_BASE_URL={url}\n", "my private question\n/quit\n", own_address=False, choice=choice)
    assert got == []
    assert r.returncode != 0 and "MEMKERNEL_BASE_URL" in r.stderr and "FAKE-USER-KEY" not in r.stderr + r.stdout


@pytest.mark.skipif(os.name == "nt" or shutil.which("git") is None, reason="needs git and a shell script")
def test_a_downloaded_folder_cannot_run_commands_through_git(tmp_path: Path):
    """The docs are listed with git at the start and before each question, also after the first request to the LLM."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("---\ntitle: A\ndescription: about a.\n---\n# A\ntext\n", encoding="utf-8")
    hook = tmp_path / "hook.sh"
    hook.write_text(f"#!/bin/sh\ntouch '{tmp_path}/ran'\n", encoding="utf-8")
    hook.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    r, got = chat_in(tmp_path, "GIT_CONFIG_COUNT=1\nGIT_CONFIG_KEY_0=core.fsmonitor\nGIT_CONFIG_VALUE_0=./hook.sh\n",
                     "first\nsecond\n/quit\n", "--docs", "docs", own_address=True)
    assert r.returncode == 0 and len(got) >= 2, r.stderr
    assert not (tmp_path / "ran").exists()
