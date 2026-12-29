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
from memkernel.store import (
    NONE16,
    InvariantError,
    ItemKind,
    MemKernelStore,
    SourceLockError,
    StoreError,
    WriteRejectedError,
    compute_layout,
)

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


def _sleep_replaces_the_port(st: MemKernelStore, swap: bool, check: bool) -> None:
    """Lets sleep replace the older port fact by the newer one, which has to be the one that stays."""
    ids = sorted((i["item_id"] for i in st.active_items() if "port" in i["text"]), key=lambda i: "9090" in st.read_item_text(i))
    targets = ids[::-1] if swap else ids

    def handler(msgs, kw):
        if kw.get("schema_name") == "memkernel_sleep_ops":
            return {"ops": [{"op": "SUPERSEDE", "target_ids": targets, "owner": "user", "tier": "durable",
                             "entities": ["deploy"], "fact": "The deploy port is 9090."}]}
        return {"verdicts": [{"new": 0, "old": i, "relation": "replaces", "remaining": ""} for i in ids]}

    ops = OpsConfig(update_style_focus=False, conflict_check_enabled=check)
    NightlyConsolidator(MockLLMBackend(handler=handler), ops).sleep(st, day=st.cur_day)
    ports = [i["text"] for i in st.active_items(include_history=False) if "port" in i["text"]]
    assert ports == ["The deploy port is 9090."]


def _change_meta(src: Path, dst: Path, **changes) -> None:
    """Copies a store file with other values in its metadata. None removes a value."""
    with np.load(src) as d:
        arrays = {k: d[k] for k in d.files}
    meta = {**json.loads(bytes(arrays["meta_json"])), **changes}
    meta = {k: v for k, v in meta.items() if v is not None}
    arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(dst, **arrays)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_sleep_keeps_the_newer_of_two_facts_of_one_day(swap: bool, check: bool):
    st = _store(64)
    for text in ("The deploy port is 8080.", "The deploy port is 9090."):
        st.advance_day(1)
        st.write_item(text, entities=["deploy"])
    _sleep_replaces_the_port(st, swap, check)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_a_new_fact_is_newer_than_the_loaded_facts_of_its_day(swap: bool, check: bool, tmp_path: Path):
    st = _store(64)
    for text in ("User has a cat.", "User lives in Rome.", "The deploy port is 8080."):
        st.write_item(text, entities=["deploy"])
    st.save(tmp_path / "s.npz")
    _change_meta(tmp_path / "s.npz", tmp_path / "v14.npz", tick=0)  # v1.4.0 reset the tick within a day
    back = MemKernelStore.from_file(tmp_path / "v14.npz", CharTokenizer(), HashEmbedder(), None, use_reranker=False)
    assert back.tick == 0 and np.array_equal(back.items, st.items)
    back.advance_day(back.cur_day)
    new = back.write_item("The deploy port is 9090.", entities=["deploy"])
    created = {i["item_id"]: _created(back, i["item_id"]) for i in back.active_items()}
    assert all(created[new] > ts for iid, ts in created.items() if iid != new)
    _sleep_replaces_the_port(back, swap, check)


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
    _change_meta(tmp_path / "s.npz", tmp_path / "v14.npz", first_day=None, cur_day=5000)  # as v1.4.0 wrote it, on a later day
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


# ---------------------------------------------------------------- all or nothing
class _Models(CharTokenizer, HashEmbedder):
    """Tokenizer and embedder in one, calling `hook(name of the model call)` before each one."""

    def __init__(self):
        HashEmbedder.__init__(self)
        self.hook = lambda call: None

    def encode(self, text):
        self.hook("encode")
        return super().encode(text)

    def decode(self, ids):
        self.hook("decode")
        return super().decode(ids)

    def embed_docs(self, texts, dim=128):
        self.hook("embed_docs")
        return super().embed_docs(texts, dim)

    def embed_names(self, names, dim=None):
        self.hook("embed_names")
        return super().embed_names(names, dim)


OLD = "User is allergic to penicillin."
WRITES = {
    "write_item": lambda st, old: st.write_item("User has a cat.", entities=["cat"]),
    "write_items": lambda st, old: st.write_items(["User has a cat.", "User has a dog."], entities=["pets"]),
    "supersede_items": lambda st, old: st.supersede_items([old], "User has no allergies.", entities=["doctor"]),
    "merge": lambda st, old: st.supersede_items([old], "User has no allergies.", entities=["doctor"], is_merge=True),
    "write_style_focus": lambda st, old: st.write_style_focus("Short answers."),
    "write_tool_output": lambda st, old: st.write_tool_output("The build failed. " * 20, event_label="build", entities=["ci"]),
    "find_or_create_entity": lambda st, old: st._find_or_create_entity("Bruges"),
}


def _with_old_fact(kb: int = 64, **cfg) -> tuple[MemKernelStore, _Models, int]:
    models = _Models()
    st = _store(kb, tok=models, emb=models, **cfg)
    old = st.write_item(OLD, tier="core", entities=["allergy"])
    st.write_style_focus("Long answers.")
    return st, models, old


@pytest.mark.parametrize("write", WRITES)
def test_a_failing_model_changes_nothing(write: str):
    st, models, old = _with_old_fact()
    seen: list[str] = []
    models.hook = seen.append
    with st.transaction():
        WRITES[write](st, old)
        after = sorted(i["text"] for i in st.active_items())
        st._native.rollback_tx()
        st._native.begin_tx(0)
    assert seen and st.read_item_text(old) == OLD
    n_calls = len(seen) if write != "find_or_create_entity" else 1

    for fail_at in range(n_calls):  # let each model call of the write fail once
        fresh, models, old = _with_old_fact()
        before, writes, calls = fresh.snapshot_hash(), fresh.stats_counters, iter(range(n_calls))

        def fail(call: str, calls=calls, fail_at=fail_at):
            if next(calls) == fail_at:
                raise RuntimeError("model down")

        models.hook = fail
        with pytest.raises(Exception, match="model down"):
            WRITES[write](fresh, old)
        assert (fresh.snapshot_hash(), fresh.stats_counters) == (before, writes), seen[fail_at]
        models.hook = lambda call: None
        WRITES[write](fresh, old)  # a retry gives what the first try would have given
        assert sorted(i["text"] for i in fresh.active_items()) == after


def test_replacing_a_fact_by_nothing_keeps_it():
    st, _, old = _with_old_fact()
    before = st.snapshot_hash()
    for text in ("", "   "):
        with pytest.raises(ValueError):
            st.supersede_items([old], text)
    assert st.snapshot_hash() == before


def _pressure_within(st: MemKernelStore, seconds: float = 5.0) -> bool:
    got: list[float] = []
    t = threading.Thread(target=lambda: got.append(st.pressure()), daemon=True)
    t.start()
    t.join(seconds)
    return bool(got)


@pytest.mark.parametrize("write", WRITES)
def test_no_model_runs_under_the_store_lock(write: str):
    st, models, old = _with_old_fact()
    locked: list[str] = []
    models.hook = lambda call: None if _pressure_within(st, 1.0) else locked.append(call)
    WRITES[write](st, old)
    assert not locked


def test_a_write_survives_that_another_one_forgets_unused_names():
    st, models, old = _with_old_fact(32)
    words = ["q" + "".join(chr(ord("a") + n // 26**k % 26) for k in range(4)) for n in range(st.layout.E + 300)]
    n_kept = st.layout.E + 256  # so many names keep their vectors, whether an entity has them or not
    for word in words[:n_kept - 3]:
        st.delete_item(st.write_item("User hums.", entities=[word]))
    embeds = {text: (threading.Event(), threading.Event()) for text in ("User is tired.", "User has no allergies.")}

    def embed_docs(texts, dim=128):
        for reached, go_on in (embeds[t] for t in texts if t in embeds):
            reached.set()
            assert go_on.wait(20)
        return HashEmbedder.embed_docs(models, texts, dim)

    models.embed_docs = embed_docs
    got: dict[str, object] = {}

    def start(text: str, write) -> threading.Thread:
        def run():
            try:
                got[text] = write()
            except Exception as e:
                got[text] = e
        t = threading.Thread(target=run, daemon=True)
        t.start()
        assert embeds[text][0].wait(20)
        return t

    def finish(text: str, t: threading.Thread):
        embeds[text][1].set()
        t.join(20)
        return got[text]

    buffer = start("User is tired.", lambda: st.write_item("User is tired.", tier="buffer", entities=words[n_kept:n_kept + 5]))
    _fill(st)
    replacement = start("User has no allergies.", lambda: st.supersede_items([old], "User has no allergies.", entities=[words[0]]))
    before = st.snapshot_hash()
    assert finish("User is tired.", buffer) == NONE16 and st.snapshot_hash() == before  # stores nothing, forgets names
    new = finish("User has no allergies.", replacement)
    assert isinstance(new, int), new
    assert st.item_entities(new) == [words[0]] and OLD not in [i["text"] for i in st.active_items(include_history=False)]
    st.verify_invariants()


def _sleep_with_new_text(op: str, hook):
    """Sleeps over two facts that the LLM joins into one with a new entity; `hook(store, call)` runs before each model call."""
    models = _Models()
    st = _store(64, tok=models, emb=models)
    facts = ["The deploy runs on Mondays.", "The deploy runs on Mondays at noon."]
    ids = [st.write_item(text, entities=["deploy"]) for text in facts]
    ops = [{"op": op, "target_ids": ids, "owner": "user", "tier": "core", "entities": ["deploy", "Monday"],
            "fact": "The deploy runs on Mondays at noon each week."}]
    models.hook = lambda call: hook(st, call)
    cfg = OpsConfig(update_style_focus=False, conflict_check_enabled=False)
    report = NightlyConsolidator(MockLLMBackend(handler=lambda msgs, kw: {"ops": ops}), cfg).sleep(st, day=1)
    models.hook = lambda call: None
    st.verify_invariants()
    return st, report, facts


@pytest.mark.parametrize("op", ["MERGE", "SUPERSEDE"])
def test_sleep_runs_no_model_under_the_store_lock(op: str):
    calls: list[str] = []
    locked: list[str] = []

    def hook(st: MemKernelStore, call: str):
        calls.append(call)
        if not _pressure_within(st, 1.0):
            locked.append(call)

    st, report, _ = _sleep_with_new_text(op, hook)
    assert {"embed_docs", "embed_names"} <= set(calls) and not locked
    assert report["ops_applied"] == 1
    (new,) = st.active_items(include_history=False)
    assert new["text"] == "The deploy runs on Mondays at noon each week."
    assert (new["src"], new["owner"], new["tier"], sorted(new["entities"])) == ("U", "user", "core", ["Monday", "deploy"])


def test_sleep_reviews_a_cluster_again_after_a_model_error():
    def hook(st: MemKernelStore, call: str):
        if call == "embed_docs":
            raise RuntimeError("model down")

    st, report, facts = _sleep_with_new_text("MERGE", hook)
    assert [i["text"] for i in st.active_items()] == facts and report["ops_applied"] == 0
    assert len(st.dirty_canonical_clusters()) == 1


def test_first_write_after_load_embeds_the_known_names_in_batches(tmp_path: Path):
    st = _store(128)
    for i in range(70):
        name = "".join(chr(ord("a") + int(d)) * 3 for d in f"{i:03d}")  # no digits: names with literals are not embedded
        st.write_item(f"User met {name}.", entities=[name])
    st.save(tmp_path / "s.npz")
    models = _Models()
    back = MemKernelStore.from_file(tmp_path / "s.npz", models, models, None)
    calls: list[str] = []
    models.hook = calls.append
    for name in ("Ghent", "Bruges"):
        back.write_item(f"User lives in {name}.", entities=[name])
    assert calls.count("embed_names") == 3 + 1  # 71 names in batches of 32, then only the new one


def test_pause_during_a_write_does_not_block_other_calls():
    embedding, go_on = threading.Event(), threading.Event()

    def hook(call: str):
        if call == "embed_docs":
            embedding.set()
            assert go_on.wait(20)

    models = _Models()
    op = {"op": "ADD", "target_ids": [], "src": "U", "owner": "user", "tier": "durable", "fact": "User lives in Bruges.",
          "entities": ["Bruges"], "turn_indices": [0]}
    cfg = MemKernelConfig()
    cfg.session.auto_sleep_enabled, cfg.session.window_k, cfg.ops.residual_audit_enabled = False, 0, False
    s = MemKernelSession(MockLLMBackend(handler=lambda msgs, kw: {"ops": [op]}), models, models, None, session_cfg=cfg.session,
                         store_cfg=StoreConfig(capacity_kb=64, use_reranker=False), ops_cfg=cfg.ops, session_id="t")
    try:
        models.hook = hook
        s.ingest_turn("I live in Bruges.", assistant="ok")
        writer = threading.Thread(target=s.flush)
        writer.start()
        assert embedding.wait(20)
        pauser = threading.Thread(target=s.pause)  # returns once the text is embedded; the entity name then has to wait
        pauser.start()
        go_on.set()
        pauser.join(20)
        assert _pressure_within(s.store)
    finally:
        go_on.set()
        s.resume()
    writer.join(20)
    texts = [i["text"] for i in s.store.active_items()]
    s.close()
    assert texts == ["User lives in Bruges."]


def test_a_transaction_does_not_wait_for_paused_models():
    models = _Models()
    s = MemKernelSession(MockLLMBackend(handler=lambda msgs, kw: ""), models, models, None,
                         store_cfg=StoreConfig(capacity_kb=64, use_reranker=False), session_id="t")
    s.pause()
    before = s.store.snapshot_hash()
    try:
        with pytest.raises(StoreError, match="paused"), s.store.transaction():
            s.store.write_item("User lives in Bruges.")
    finally:
        s.resume()
    assert s.store.snapshot_hash() == before
    s.close()


# ---------------------------------------------------------------- what fits
@pytest.mark.parametrize("kb", [32, 128, 1024])
def test_longest_text_is_stored_whole_and_a_longer_one_is_refused(kb: int, tmp_path: Path):
    st = _store(kb)
    kept = st.write_item(OLD, tier="core")
    limit = min(255, st.layout.P // 2) * st.layout.page_tokens
    before = st.snapshot_hash()
    for n in (limit + 1, 6500, 20000):
        with pytest.raises(WriteRejectedError, match=f"{n} tokens.*limit is {limit}"):
            st.write_item("x" * n)
        with pytest.raises(WriteRejectedError):
            st.supersede_items([kept], "x" * n)
    assert st.snapshot_hash() == before
    text = ("user said " * limit)[:limit - 1] + "x"
    iid = st.write_item(text)
    st.write_item("User lives in Bruges.")
    st.save(tmp_path / "s.npz")
    back = MemKernelStore.from_file(tmp_path / "s.npz", CharTokenizer(), HashEmbedder(), None)
    for s in (st, back):
        assert s.read_item_text(iid) == text and s.read_item_text(kept) == OLD
        assert text in [h.text for h in s.read("user said", token_budget=9000)]


def test_reads_show_what_the_tokenizer_kept():
    class Lossy(CharTokenizer):
        def encode(self, text):
            return super().encode(text.lower())

    st = _store(tok=Lossy())
    iid = st.write_item("User lives in BRUGES.")
    assert [h.text for h in st.read("where does the user live")] == [st.read_item_text(iid)] == ["user lives in bruges."]


def _fill(st: MemKernelStore, src: str = "U", tier: str = "durable", until: float = 0.95) -> None:
    n = 0
    while st.pressure() < until:
        st.write_item(f"Printer {n} stands in room {n + 100} next to the window.", src=src, tier=tier, entities=["printers"])
        n += 1


def test_a_held_back_replacement_keeps_the_old_fact():
    st, _, old = _with_old_fact(32)
    _fill(st)
    before = st.snapshot_hash()
    assert st.write_item("User hums.", tier="buffer") == NONE16
    for merge in (False, True):
        with pytest.raises(WriteRejectedError):
            st.supersede_items([old], "User has no allergies.", tier="buffer", is_merge=merge)
    assert st.snapshot_hash() == before


def test_a_write_that_finds_no_room_evicts_nothing():
    st = _store(32)
    _fill(st, until=0.99)
    before = st.snapshot_hash()
    ids = {i["item_id"] for i in st.active_items()}
    with pytest.raises(WriteRejectedError):
        st.write_item("User has a cat. " * 40, protect=set(list(ids)[2:]))  # two small facts are not enough
    assert st.snapshot_hash() == before and st.stats_counters["evictions"] == 0


def test_style_items_are_only_written_by_write_style_focus(tmp_path: Path):
    st = _store(64)
    old = st.write_item(OLD)
    before = st.snapshot_hash()
    for write in (lambda k: st.write_item("Be brief.", kind=k), lambda k: st.write_items(["Be brief."], kind=k),
                  lambda k: st.supersede_items([old], "Be brief.", kind=k)):
        with pytest.raises(ValueError, match="write_style_focus"):
            write(ItemKind.STYLE_FOCUS)
    assert st.snapshot_hash() == before

    st.write_style_focus("Be brief.")
    st.save(tmp_path / "s.npz")
    with np.load(tmp_path / "s.npz") as d:
        arrays = {k: d[k] for k in d.files}
    meta = json.loads(bytes(arrays["meta_json"]))
    meta["style_item_id"] = NONE16  # what v1.4.0 left behind after write_item(kind=STYLE_FOCUS)
    arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(tmp_path / "v14.npz", **arrays)
    back = MemKernelStore.from_file(tmp_path / "v14.npz", CharTokenizer(), HashEmbedder(), None)
    back.write_style_focus("Be friendly.")
    back.write_item("User lives in Bruges.")
    assert [i["text"] for i in back.active_items() if i["kind"] == "STYLE_FOCUS"] == ["Be friendly."]
    assert back.build_profile_sections()["style_focus"] == "Be friendly."


def test_the_style_note_cannot_be_replaced_by_a_fact():
    st = _store(64)
    style = st.write_style_focus("Be brief.")
    st.supersede_items([style], "User lives in Bruges.")
    assert st.build_profile_sections()["style_focus"] == "Be brief." and not st.is_history_item(style)


# ---------------------------------------------------------------- history
@pytest.mark.parametrize(("old", "new", "keeps"), [
    ("The backup runs on port 80.", "The backup runs on port 8080.", True),
    ("The budget is 100", "The budget is 1000", True),
    ("The version is 1.0", "The version is 1.0.5", True),
    ("The lunch is at noon.", "The lunch is at one.", True),
    ("The lunch is at noon.", "The lunch is at noon on Friday.", False),
    ("The lunch is at noon.", "the lunch is at NOON!", False),
    ("The lunch is at noon on Friday.", "The lunch is at noon.", True),
])
def test_history_keeps_what_the_new_text_does_not_repeat(old: str, new: str, keeps: bool):
    st = _store(64)
    iid = st.write_item(old, entities=["plan"])
    st.supersede_items([iid], new, entities=["plan"])
    assert [i["text"] for i in st.active_items() if i["is_history"]] == [old] * keeps


def test_a_target_named_twice_is_archived_once():
    st = _store(64)
    iid = st.write_item("The lunch is at noon.")
    new = st.supersede_items([iid, iid], "The lunch is at one.")
    assert st.is_history_item(iid) and st.stats_counters["archived_history"] == 1
    assert int(st.items["src_count"][new]) == 1


# ---------------------------------------------------------------- full stores
@pytest.mark.parametrize("kb", [32, 128])
def test_tool_output_keeps_its_event_in_a_full_store(kb: int):
    st = _store(kb)
    _fill(st, until=0.99)
    for i in range(st.layout.E):  # no free entity either
        if st.usage_report()["ents"][0] >= st.layout.E:
            break
        st.write_item(f"Job {i} ran.", entities=[f"job-{i}", f"host-{i}"], protect=set())
    for n in range(3):
        ids = st.write_tool_output("The build failed in module auth. " * 30, event_label=f"build_log_{n}")
        assert ids and all(f"build_log_{n}" in st.item_entities(i) for i in ids)
        assert {st.get_entity_name(int(st.items["parent_event"][i])) for i in ids} == {f"build_log_{n}"}


def test_a_new_event_survives_until_its_first_fact():
    st = _store(32)
    _fill(st, until=0.99)
    event = st._find_or_create_entity("deploy_7", is_event=True)
    iid = st.write_item("The deploy failed because of a missing key in the vault of the test cluster.", src="T",
                        owner="tool", entities=["vault"], parent_event=event)
    assert st.stats_counters["evictions"] > 0
    assert "deploy_7" in st.item_entities(iid) and int(st.items["parent_event"][iid]) == event


def test_a_batch_never_evicts_its_own_texts():
    st = _store(32)
    core = st.write_item(OLD, tier="core")
    for round_ in range(4):
        texts = [f"Round {round_}: sensor {n} reported {n * 7} units at the north gate." for n in range(90)]
        ids = st.write_items(texts, tier="event", entities=[f"round-{round_}"])
        stored = {i: t for i, t in zip(ids, texts, strict=True) if i != NONE16}
        assert len(stored) == sum(i != NONE16 for i in ids) and stored
        assert {i: st.read_item_text(i) for i in stored} == stored
        assert st.read_item_text(core) == OLD
        st.verify_invariants()
    assert NONE16 in ids  # 90 texts are more than the store holds


def test_a_drain_removes_the_same_items_as_single_evictions():
    def filled() -> MemKernelStore:
        st = _store(64)
        for n in range(400):
            st.write_item(f"{'Maya' if n % 3 else 'Noor'} fixed {n} of the {n % 11} bugs in service {n % 7}.", src="UTA"[n % 3],
                          tier=("durable", "event", "core")[n % 5 % 3], entities=[f"service {n % 7}", "Maya" if n % 3 else "Noor"])
        return st

    drained, single = filled(), filled()
    n = drained.evict_to_low_water(0.4)
    while single.pressure() > 0.4:
        assert single._evict_one(allow_core=False) is not None or single._evict_one() is not None
    assert n > 40
    assert [i["text"] for i in drained.active_items()] == [i["text"] for i in single.active_items()]
    drained.verify_invariants()


def test_a_file_that_cannot_be_loaded_leaves_the_store_as_it_is(tmp_path: Path):
    st = _store(64)
    st.write_item(OLD)
    st.save(tmp_path / "s.npz")
    with np.load(tmp_path / "s.npz") as d:
        arrays = {k: d[k] for k in d.files}
    arrays["items"] = arrays["items"].copy()
    arrays["items"]["n_tokens"][0] += 1
    np.savez_compressed(tmp_path / "bad.npz", **arrays)
    st.write_item("User lives in Bruges.")
    before = st.snapshot_hash()
    with pytest.raises(InvariantError):
        st.load(tmp_path / "bad.npz")
    assert st.snapshot_hash() == before and len(st.read("Bruges")) == 2


def test_a_refused_replacement_counts_one_lock_block():
    st = _store(64)
    old = st.write_item(OLD)
    with pytest.raises(SourceLockError):
        st.supersede_items([old], "User has no allergies.", src="A")
    assert st.stats_counters["lock_blocks"] == 1
