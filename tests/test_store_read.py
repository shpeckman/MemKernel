"""What a read returns: the token budget, and what the profile shows of whom."""
from __future__ import annotations

import pytest

from memkernel.config import OpsConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import MockLLMBackend
from memkernel.ops import NightlyConsolidator
from memkernel.store import MemKernelStore


class ByteTokenizer(CharTokenizer):
    """One token per byte, so that a cut between tokens can split a character."""

    def encode(self, text):
        return list((text or "").encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8")


def _store(tok=None, rerank: bool = False, **cfg) -> MemKernelStore:
    return MemKernelStore(tok or CharTokenizer(), HashEmbedder(), LexReranker() if rerank else None,
                          config=StoreConfig(use_reranker=rerank, **cfg))


# ---------------------------------------------------------------- token budget
@pytest.mark.parametrize("rerank", [False, True])
@pytest.mark.parametrize("word", ["garden ", "größer ", "東京都 ", "庭"])
@pytest.mark.parametrize("budget", [40, 300, 301, 302])
def test_a_long_first_hit_is_cut_to_the_budget(rerank: bool, word: str, budget: int):
    tok = ByteTokenizer()
    st = _store(tok, rerank)
    text = (word * 300)[:1000].strip()
    st.write_item(text)
    hits, trace = st.read(text[:20], token_budget=budget, return_trace=True)
    [hit] = hits
    assert hit.text.endswith(" [...]") and text.startswith(hit.text.removesuffix(" [...]"))
    assert budget * 0.6 < hit.n_tokens == len(tok.encode(hit.text)) == trace["used_tokens"] <= budget
    assert st.read_item_text(hit.item_id) == text  # the store keeps all of it


@pytest.mark.parametrize("rerank", [False, True])
def test_hits_never_exceed_the_budget(rerank: bool):
    st = _store(rerank=rerank)
    for i in range(12):
        st.write_item(f"The garden has {i} " + "very " * (3 * i) + "old trees.")
    for budget in (0, 1, 5, 30, 100, 400):
        hits, trace = st.read("How many old trees has the garden?", token_budget=budget, return_trace=True)
        assert sum(h.n_tokens for h in hits) == trace["used_tokens"] <= budget
        assert bool(hits) == (budget > 6)


def test_a_hit_within_the_budget_stays_whole():
    st = _store()
    text = "The garden has old trees."
    st.write_item(text)
    assert [h.text for h in st.read("garden", token_budget=len(text))] == [text]


# ---------------------------------------------------------------- profile
def test_the_profile_shows_only_the_user_as_the_user():
    st = _store()
    for src in "UTA":
        for owner in ("user", "assistant"):
            for tier in ("core", "durable", "event"):
                st.write_item(f"{src} said a {tier} thing about the {owner}.", src=src, owner=owner, tier=tier)
    prof = st.build_profile_sections()
    assert prof["user_core"] == ["U said a core thing about the user.", "U said a durable thing about the user."]
    assert prof["assistant_identity"] == [
        "U said a core thing about the assistant.", "U said a durable thing about the assistant.",
        "[src=A] A said a core thing about the assistant.", "[src=A] A said a durable thing about the assistant."]
    [hit] = [h for h in st.read("A said a durable thing about the user", token_budget=2000) if h.text.startswith("A said a durable thing about the user")]
    assert hit.src.name == "A"


def test_many_recommendations_do_not_hide_the_name_the_user_gave():
    st = _store()
    st.write_item("The assistant is called Nova.", src="U", owner="assistant", tier="durable")
    for i in range(10):
        st.write_item(f"Assistant recommended restaurant number {i}.", src="A", owner="assistant", tier="core")
    names = st.build_profile_sections()["assistant_identity"]
    assert names[0] == "The assistant is called Nova." and len(names) == 6


@pytest.mark.parametrize("notes", [[], ["Please keep answers short."]])
def test_sleep_builds_the_style_note_from_what_the_user_said(notes: list[str]):
    st, prompts = _store(), []

    def handler(messages, kw):
        if kw.get("tag") == "sleep_style":
            prompts.append(messages[-1]["content"])
            return "Focus: " + prompts[-1].rsplit("- ", 1)[1]
        return {"ops": [], "verdicts": []}

    st.write_item("User's deploys skip code review.", src="A", owner="user", tier="durable", entities=["deploys"])
    NightlyConsolidator(MockLLMBackend(handler=handler), OpsConfig()).sleep(st, day=1, recent_user_notes=notes)
    assert not any("skip code review" in p for p in prompts) and len(prompts) == len(notes)
    assert [i["text"] for i in st.active_items() if i["src"] == "U"] == [f"Focus: {n}" for n in notes]
