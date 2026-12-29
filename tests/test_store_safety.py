"""Store writes either happen completely or leave the store as it was, and no model runs under the store lock."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from memkernel.config import MemKernelConfig, OpsConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.llm import MockLLMBackend
from memkernel.ops import NightlyConsolidator
from memkernel.session import MemKernelSession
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


# ---------------------------------------------------------------- order and dates
def _created(st: MemKernelStore, iid: int) -> int:
    return int(st.items["created"][iid])


def test_facts_of_one_day_keep_their_order():
    st = _store()
    ids = []
    for text in ("The meeting is at 3 pm.", "The meeting is at 5 pm.", "The meeting is at 7 pm."):
        st.advance_day(1)  # every turn names its day, also when it is still the same one
        ids.append(st.write_item(text))
    assert [_created(st, i) for i in ids] == sorted({_created(st, i) for i in ids})
    st.advance_day(2)
    assert (st.cur_day, st.tick) == (2, 0)
    st.advance_day(1)
    assert st.cur_day == 2


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_sleep_keeps_the_newer_of_two_facts_of_one_day(swap: bool, check: bool):
    st = _store(64)
    ids = []
    for text in ("The deploy port is 8080.", "The deploy port is 9090."):
        st.advance_day(1)
        ids.append(st.write_item(text, entities=["deploy"]))
    targets = ids[::-1] if swap else ids

    def handler(msgs, kw):
        if kw.get("schema_name") == "memkernel_sleep_ops":
            return {"ops": [{"op": "SUPERSEDE", "target_ids": targets, "owner": "user", "tier": "durable",
                             "entities": ["deploy"], "fact": "The deploy port is 9090."}]}
        return {"verdicts": [{"new": 0, "old": i, "relation": "replaces", "remaining": ""} for i in ids]}

    NightlyConsolidator(MockLLMBackend(handler=handler), OpsConfig(update_style_focus=False, conflict_check_enabled=check)).sleep(st, day=1)
    assert [i["text"] for i in st.active_items(include_history=False)] == ["The deploy port is 9090."]


def test_calendar_days_keep_their_dates(tmp_path: Path):
    st = _store()
    days = [20450, 20451, 20460, 20461]
    for d in days:
        st.advance_day(d)
        st.write_item(f"The meeting of day {d} was short.")
    st.save(tmp_path / "s.npz")
    back = MemKernelStore.from_file(tmp_path / "s.npz", CharTokenizer(), HashEmbedder(), None)
    for s in (st, back):
        assert [i["day"] for i in s.active_items()] == days
        assert sorted(h.day for h in s.read("meeting", token_budget=4000)) == days


def test_facts_still_age_with_calendar_days():
    st = _store()
    st.advance_day(20450)
    iid = st.write_item("The meeting was short.")
    fresh = st._eviction_key(iid)[1]
    st.advance_day(20480)
    assert st._eviction_key(iid)[1] < 0.95 * fresh


def test_dates_older_than_the_range_become_the_oldest_day():
    st = _store()
    ids = [st.write_item(f"User lived in Ghent for {n} years.") for n in range(3)]
    st.advance_day(3)
    ids.append(st.write_item("User moved to Bruges."))  # a later day, but a smaller number within it
    st.advance_day(20250000)
    ids.append(st.write_item("User moved to Ostend."))
    st.advance_day(20250010)
    ids.append(st.write_item("User moved to Bruges again."))
    day = {i["item_id"]: i["day"] for i in st.active_items()}
    assert [day[i] for i in ids] == [20250010 - 4095] * 4 + [20250000, 20250010]
    created = [_created(st, i) for i in ids]
    assert created == sorted(set(created))
    st.verify_invariants()


def test_v14_file_with_large_days_loads_unchanged(tmp_path: Path):
    st = _store()
    st.advance_day(100)
    old = st.write_item("User lives in Ghent.")
    st.save(tmp_path / "s.npz")
    with np.load(tmp_path / "s.npz") as d:
        arrays = {k: d[k] for k in d.files}
    meta = json.loads(bytes(arrays["meta_json"]))
    del meta["first_day"]  # as v1.4.0 wrote it, on a later day
    meta["cur_day"] = 5000
    arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(tmp_path / "v14.npz", **arrays)
    back = MemKernelStore.from_file(tmp_path / "v14.npz", CharTokenizer(), HashEmbedder(), None)
    assert np.array_equal(back.items, st.items) and back.active_items()[old]["day"] == 100
    new = back.write_item("User lives in Bruges.")
    assert {i["item_id"]: i["day"] for i in back.active_items()} == {old: 905, new: 5000}


def test_prefetch_does_not_serve_a_fact_that_was_retired_since():
    judging, answer = threading.Event(), threading.Event()

    def handler(msgs, kw):
        if "conflict" in str(kw.get("tag")):
            judging.set()
            assert answer.wait(20)
            return {"verdicts": [{"new": 0, "old": 0, "relation": "replaces", "remaining": ""}]}
        return {"ops": [{"op": "SUPERSEDE", "target_ids": [0], "src": "U", "owner": "user", "tier": "durable",
                         "fact": "The deploy port is 9090.", "entities": ["deploy"], "turn_indices": [0]}]}

    cfg = MemKernelConfig()
    cfg.session.auto_sleep_enabled, cfg.session.window_k, cfg.ops.residual_audit_enabled = False, 0, False
    s = MemKernelSession(MockLLMBackend(handler=handler), CharTokenizer(), HashEmbedder(), None, session_cfg=cfg.session,
                         store_cfg=StoreConfig(capacity_kb=64, use_reranker=False), ops_cfg=cfg.ops, session_id="t")
    try:
        assert s.store.write_item("The deploy port is 8080.", entities=["deploy"]) == 0
        s.ingest_turn("The deploy port is 9090.", assistant="ok")
        writer = threading.Thread(target=s.flush)
        writer.start()
        assert judging.wait(20)
        s.prefetch("What is the deploy port?")
        s.wait_prefetch()
        answer.set()
        writer.join(20)
        valid = [h["text"] for h in s.recall("What is the deploy port?")["hits"] if not h["is_history"]]
    finally:
        answer.set()
        s.close()
    assert valid == ["The deploy port is 9090."], json.dumps(valid)
