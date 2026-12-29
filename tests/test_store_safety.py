"""Store writes either happen completely or leave the store as it was, and no model runs under the store lock."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.store import MemKernelStore, StoreError, compute_layout

ROOT = Path(__file__).resolve().parent.parent


def _store(kb: int = 32, *, tok=None, emb=None, **cfg) -> MemKernelStore:
    return MemKernelStore(tok or CharTokenizer(), emb or HashEmbedder(), None,
                          config=StoreConfig(capacity_kb=kb, use_reranker=False, **cfg))


# ---------------------------------------------------------------- layout and embedder checks
@pytest.mark.parametrize("bad", [{"page_tokens": 0}, {"page_tokens": -1}, {"page_tokens": 256}, {"dim": 0}, {"dim": -1}])
def test_layout_rejects_page_tokens_and_dim_out_of_range(bad: dict):
    with pytest.raises(ValueError, match=next(iter(bad))):
        compute_layout(**bad)


def test_largest_page_size_still_stores_every_token():
    st = _store(128, page_tokens=255)
    text = "a long note " * 60
    assert st.read_item_text(st.write_item(text)) == text.strip()


def test_zero_page_tokens_does_not_kill_the_process():
    code = ("from memkernel import _native as N\n"
            "c = N.StoreConfig(); c.page_tokens = 0\n"
            "try: N.Store(c, tok=None, emb=None).write_item('x', index_vec=False)\n"
            "except ValueError as e: print('refused', e)\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "refused page_tokens" in r.stdout, (r.returncode, r.stderr)


class _FixedLength(HashEmbedder):
    """Returns vectors of a set length, whatever length was asked for."""

    def __init__(self, docs: int = 128, query: int = 128):
        super().__init__()
        self.n_docs, self.n_query = docs, query

    def embed_docs(self, texts, dim=128):
        return super().embed_docs(texts, dim=self.n_docs)

    def embed_query(self, text, dim=128):
        return super().embed_query(text, dim=self.n_query)


def test_short_query_vector_is_an_error():
    st = _store(emb=_FixedLength(query=16))
    st.write_item("User lives in Rome.")
    with pytest.raises(StoreError, match="embed_query returned 16 values"):
        st.read("Rome")


def test_longer_vectors_are_cut_per_text():
    texts = ["User lives in Rome.", "Maya likes tea.", "The port is 8080."]
    want, got = _store(), _store(emb=_FixedLength(docs=256, query=256))
    want.write_items(texts)
    got.write_items(texts)
    assert np.array_equal(got.idx_vecs, want.idx_vecs)
    assert [h.text for h in got.read("Rome")] == [h.text for h in want.read("Rome")]
