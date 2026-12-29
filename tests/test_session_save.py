"""save() commits recent turns, failed batches are tried again, and a failed day change keeps its turn."""
from __future__ import annotations

import re

import pytest

from memkernel.config import OpsConfig, SessionConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import MockLLMBackend
from memkernel.session import MemKernelSession

FACT = re.compile(r"\[turn=\d+\] \(day=\d+\) \[U\] (\w+ owns printer \w+\.)")  # batch turns, not [prior] context


class Extractor:
    """Stores every 'X owns printer Y.' sentence it is shown; fails while `down` is set."""

    def __init__(self) -> None:
        self.down = False
        self.seen: list[str] = []

    def __call__(self, msgs, kw):
        if self.down:
            raise RuntimeError("HTTP 503")
        if kw.get("schema_name") == "memkernel_memory_ops":
            text = "\n".join(str(m.get("content", "")) for m in msgs)
            facts = FACT.findall(text)
            self.seen += facts
            return {"ops": [{
                "op": "ADD", "target_ids": [], "src": "U", "owner": "user", "tier": "durable",
                "entities": [f.split()[0].lower()], "fact": f, "turn_indices": [0],
            } for f in facts]}
        if kw.get("schema_name", "").startswith("memkernel_"):
            return {"ops": []}
        return "Noted."


def session(extractor: Extractor, **kw) -> MemKernelSession:
    return MemKernelSession(
        MockLLMBackend(handler=extractor), CharTokenizer(), HashEmbedder(), LexReranker(),
        session_cfg=SessionConfig(arm="memkernel", model="mock-m", window_k=4, auto_sleep_enabled=False, **kw),
        store_cfg=StoreConfig(capacity_kb=64, use_reranker=False),
        ops_cfg=OpsConfig(evict_chunk=6, update_style_focus=False),
    )


def stored(sess: MemKernelSession) -> list[str]:
    return sorted(i["text"] for i in sess.store.active_items() if "printer" in i["text"])


NAMES = ["Alice", "Bob", "Carol"]


def chat_three(sess: MemKernelSession) -> None:
    for n in NAMES:
        sess.ingest_turn(f"{n} owns printer {n[0]}.", assistant="Noted.")


def test_a_short_chat_survives_save_and_load(tmp_path):
    ext = Extractor()
    sess = session(ext)
    chat_three(sess)
    sess.save(tmp_path / "s.npz")
    sess.close()
    again = session(Extractor())
    again.load(tmp_path / "s.npz")
    assert len(stored(again)) == 3
    again.close()


def test_save_keeps_the_prompt_window_and_does_not_extract_twice(tmp_path):
    ext = Extractor()
    sess = session(ext)
    chat_three(sess)
    sess.save(tmp_path / "s.npz")
    sess.chat("What else?")
    reply = [c for c in sess.llm.calls if c.get("tag") == "chat"][-1]
    sent = "\n".join(str(m.get("content", "")) for m in reply["messages"])
    assert all(f"{n} owns printer" in sent for n in NAMES)
    for i in range(12):  # pushes the saved turns out of the window
        sess.ingest_turn(f"Dan{i} owns printer D{i}.")
    sess.flush()
    assert all(ext.seen.count(f"{n} owns printer {n[0]}.") == 1 for n in NAMES)
    sess.close()


def test_a_failed_save_writes_the_file_reports_and_keeps_the_turns(tmp_path):
    ext = Extractor()
    sess = session(ext)
    chat_three(sess)
    ext.down = True
    with pytest.raises(Exception, match="503"):
        sess.save(tmp_path / "s.npz")
    assert (tmp_path / "s.npz").is_file()
    ext.down = False
    sess.save(tmp_path / "s.npz")
    assert len(stored(sess)) == 3
    sess.close()


def test_a_failed_flush_is_tried_again():
    ext = Extractor()
    sess = session(ext)
    chat_three(sess)
    ext.down = True
    with pytest.raises(Exception, match="503"):
        sess.flush()
    ext.down = False
    sess.flush()
    assert len(stored(sess)) == 3
    sess.close()


def test_without_retry_a_failed_batch_is_given_up():
    ext = Extractor()
    sess = session(ext, retry_failed_writes=False)
    chat_three(sess)
    ext.down = True
    with pytest.raises(Exception, match="503"):
        sess.flush()
    ext.down = False
    sess.flush()
    assert stored(sess) == []
    sess.close()


def test_a_failed_day_change_keeps_its_turn():
    ext = Extractor()
    sess = session(ext)
    sess.ingest_turn("Alice owns printer A.", day=1)
    sess.drain()
    ext.down = True
    sess.ingest_turn("Bob owns printer B.", day=2)
    with pytest.raises(Exception, match="503"):
        sess.drain()
    ext.down = False
    sess.ingest_turn("Carol owns printer C.", day=2)
    sess.flush()
    assert len(stored(sess)) == 3
    assert sess._native_sess.cur_day == 2
    sess.close()


def test_the_native_window_is_readable_from_python():
    sess = session(Extractor())
    chat_three(sess)
    assert [t.user for t in sess._native_sess.recent_turns()] == [f"{n} owns printer {n[0]}." for n in NAMES]
    sess.close()
