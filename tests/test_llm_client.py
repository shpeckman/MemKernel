"""The LLM client against a misbehaving server on 127.0.0.1: retries, broken streams, cache, accounting, keys and headers."""
from __future__ import annotations

import pytest

from memkernel import common, llm
from memkernel._native import neutralize_xml
from memkernel.config import LLMConfig
from memkernel.llm import build_llm_client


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
@pytest.mark.parametrize("configured, used", [("MY_GO_KEY", "MY_GO_KEY"), (LLMConfig.api_key_env, "OPENCODE_API_KEY")])
def test_go_client_reads_the_configured_key_variable(monkeypatch, configured: str, used: str):
    built = []

    class Recorder:
        chat_url = ""

        def __init__(self, cfg, override_fn=None):
            built.append(cfg)

    monkeypatch.setattr(llm._N, "LLMClient", Recorder)
    build_llm_client(LLMConfig(provider="opencode_go", base_url=llm.OPENCODE_GO_BASE, api_key_env=configured))
    assert built[0].api_key_env == used
