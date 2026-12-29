"""A model endpoint that refuses every memory write: the terminal chat and the web UI must say so."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from memkernel.config import MemKernelConfig
from memkernel.webui import HTML_PAGE, WebUIApp

ROOT = Path(__file__).resolve().parents[1]


class RefusesSchemas(BaseHTTPRequestHandler):
    """Answers everything with an empty list of memory operations, and HTTP 400 when the request has a response_format."""

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        refused = "response_format" in body
        data = json.dumps(
            {"error": {"message": "response_format is not supported"}} if refused else
            {"choices": [{"message": {"content": '{"ops": []}'}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
        ).encode()
        self.send_response(400 if refused else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def config():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), RefusesSchemas)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = MemKernelConfig.from_preset(64)
    cfg.llm.base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    cfg.llm.model = cfg.session.model = "m"
    cfg.llm.json_schema_mode = "strict"
    cfg.llm.audit_path = None
    cfg.llm.max_retries = 0
    cfg.retrieval.backend = "cpu_hash"
    cfg.retrieval.use_cache = False
    cfg.session.window_k = 1
    cfg.ops.evict_chunk = 2
    yield cfg
    srv.shutdown()
    srv.server_close()


def _chat(tmp_path: Path, cfg: MemKernelConfig, lines: list[str], *args: str) -> subprocess.CompletedProcess:
    cfg.to_file(tmp_path / "c.json")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and not k.startswith("MEMKERNEL_")}
    env |= {"PYTHONPATH": str(ROOT), cfg.llm.api_key_env: "k", "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, "-m", "memkernel.cli", "chat", "--config", str(tmp_path / "c.json"), *args],
        input="\n".join(lines) + "\n", capture_output=True, text=True, encoding="utf-8", cwd=tmp_path, env=env, timeout=60,
    )


def test_the_terminal_chat_reports_failed_writes(tmp_path: Path, config):
    snap, other = tmp_path / "x.npz", tmp_path / "y.npz"
    run = _chat(tmp_path, config, [*(f"Fact {i}." for i in range(8)), f"/save {other}", "/sleep", "Still there?"], "--save", str(snap))
    assert run.stdout.count("Assistant (") == 9, run.stderr  # the chat goes on after every failure
    before_save = run.stderr[:run.stderr.index(str(other))]
    assert "Warning: storing memories failed" in before_save and "400" in before_save
    for path in (snap, other):
        assert path.exists() and f"Saved snapshot to {path}, but without the turns" in run.stderr
    assert "memory writes failed in this session" in run.stderr.splitlines()[-1]
    assert "Traceback" not in run.stderr and run.returncode == 1


def test_a_snapshot_that_cannot_be_written_is_not_called_saved(tmp_path: Path, config):
    run = _chat(tmp_path, config, ["/quit"], "--save", str(tmp_path / "c.json" / "x.npz"))
    assert "Not saved to" in run.stderr and "Saved snapshot" not in run.stdout + run.stderr
    assert run.returncode == 1


def test_a_healthy_chat_prints_no_warning(tmp_path: Path, config):
    config.llm.json_schema_mode = "prompt"  # sends no response_format, so nothing is refused
    run = _chat(tmp_path, config, [*(f"Fact {i}." for i in range(6)), "/state", "/quit"], "--save", str(tmp_path / "x.npz"))
    assert run.returncode == 0 and run.stderr == "" and '"write_error_count": 0' in run.stdout


def test_the_web_ui_shows_failed_writes(monkeypatch, config):
    monkeypatch.setenv(config.llm.api_key_env, "k")
    app = WebUIApp(config, lazy_retrieval=True)
    try:
        for i in range(6):
            app.chat(f"Fact {i}.")
        with pytest.raises(Exception, match="400"):
            app.sleep_new_day()
        state = app.get_state()["session"]
        assert state["write_error_count"] > 0 and "400" in state["last_write_error"]
        assert app.mk_sess.cur_day == app.nomem_sess.cur_day == 2
    finally:
        app.close()
    assert '$("errBar").textContent' in HTML_PAGE  # server text must not be parsed as HTML
