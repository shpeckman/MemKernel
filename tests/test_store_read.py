"""What a read returns: the token budget, and what the profile shows of whom."""
from __future__ import annotations

import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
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
