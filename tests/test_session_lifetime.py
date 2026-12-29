"""One window and one day, owned by the native session; close() is safe during calls; failed writes are visible."""
from __future__ import annotations

import socket
import threading
import time

import pytest

from memkernel.config import OpsConfig, SessionConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import MockLLMBackend, OpenAICompatibleClient
from memkernel.session import MemKernelSession


class Backend:
    """Answers "Noted." and extracts nothing. `down` makes every memory write fail."""

    def __init__(self) -> None:
        self.down = False

    def __call__(self, msgs, kw):
        if kw.get("schema_name", "").startswith("memkernel_"):
            if self.down:
                raise RuntimeError("HTTP 503")
            return {"ops": []}
        return "Noted."


class SlowEmbedder(HashEmbedder):
    """Signals `entered` and takes a while once `slow` is set."""

    slow = False

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()

    def embed_query(self, *a, **kw):
        if self.slow:
            self.entered.set()
            time.sleep(0.3)
        return super().embed_query(*a, **kw)


def session(backend=None, *, emb=None, llm=None, ops=None, **cfg) -> MemKernelSession:
    return MemKernelSession(
        llm or MockLLMBackend(handler=backend or Backend()), CharTokenizer(), emb or HashEmbedder(), LexReranker(),
        session_cfg=SessionConfig(arm="memkernel", model="mock-m", **{"auto_sleep_enabled": False, **cfg}),
        store_cfg=StoreConfig(capacity_kb=64, use_reranker=False),
        ops_cfg=ops or OpsConfig(update_style_focus=False),
    )


def last_prompt(sess: MemKernelSession) -> str:
    call = [c for c in sess.llm.calls if c.get("tag") == "chat"][-1]
    return "\n".join(str(m.get("content", "")) for m in call["messages"])


def users(sess: MemKernelSession) -> list[str]:
    return [t.user for t in sess.recent_turns]


# ---------------------------------------------------------------- the window
@pytest.mark.parametrize("stream", [False, True])
def test_a_turn_stays_in_the_prompt_until_it_is_stored(stream: bool):
    sess = session()  # default window_k and evict_chunk
    say = (lambda text: list(sess.chat_stream(text))) if stream else sess.chat
    say("My locker code is 4711.")
    for i in range(2, 11):
        say(f"Question number {i}?")
        # Nothing was extracted from it, so the prompt is the only place that still has it.
        assert "4711" in last_prompt(sess), f"missing from the prompt of turn {i}"
        sess.drain()
    sess.close()


def test_the_prompt_stays_bounded_while_writes_fail():
    backend = Backend()
    sess = session(backend)
    backend.down = True
    for i in range(60):
        sess.ingest_turn(f"Turn {i}.")
    with pytest.raises(Exception, match="503"):
        sess.drain()
    assert len(sess.recent_turns) <= 16
    assert users(sess)[-1] == "Turn 59."
    sess.close()


def test_failed_writes_keep_the_turns_in_the_prompt():
    backend = Backend()
    sess = session(backend)
    sess.ingest_turn("Turn A.")
    sess.advance_day()  # queues the turn: too few for a batch yet
    assert users(sess) == ["Turn A."]
    backend.down = True
    for fail in (sess.flush, sess.end_day):
        with pytest.raises(Exception, match="503"):
            fail()
        assert users(sess) == ["Turn A."], fail.__name__
    backend.down = False
    sess.flush()
    assert users(sess) == []
    sess.close()


def test_load_drops_the_old_conversation(tmp_path):
    sess = session()
    sess.save(tmp_path / "empty.npz")
    sess.chat("My locker code is 4711.")
    sess.load(tmp_path / "empty.npz")
    assert users(sess) == []
    sess.chat("Hello?")
    assert "4711" not in last_prompt(sess)
    sess.close()


def test_window_k_can_change_during_a_session():
    sess = session(window_k=4, ops=OpsConfig(evict_chunk=1, update_style_focus=False))
    for i in range(4):
        sess.ingest_turn(f"Turn {i}.")
    sess.cfg.window_k = 1
    sess.ingest_turn("Turn 4.")
    sess.drain()
    assert users(sess) == ["Turn 4."]
    sess.close()


# ---------------------------------------------------------------- the day
def test_a_queued_day_change_is_not_repeated_by_chat():
    sess = session()
    sess.ingest_turn("Turn A.", day=5)
    sess.chat("Turn B.", day=5)
    sess.drain()
    assert sess.cur_day == 5
    assert users(sess) == ["Turn A.", "Turn B."]
    sess.close()


def test_the_window_survives_the_day_an_auto_sleep_began():
    sess = session(auto_sleep_enabled=True, auto_sleep_min_turns=2, auto_sleep_pressure=0.0)
    sess.ingest_turn("Turn A.")
    sess.ingest_turn("Turn B.")
    sess.drain()
    assert sess.cur_day == 2
    sess.ingest_turn("Turn C.", day=2)
    sess.drain()
    assert users(sess) == ["Turn A.", "Turn B.", "Turn C."]
    sess.close()


# ---------------------------------------------------------------- close()
def test_a_closed_session_raises_everywhere():
    sess = session()
    sess.chat("Hello.")
    native = sess._native_sess
    sess.close()
    sess.close()
    for use in (
        lambda: sess.chat("Again."), lambda: sess.recall("Again."), lambda: sess.ingest_turn("Again."), sess.flush, sess.drain,
        lambda: sess.recent_turns, lambda: sess.cur_day, sess.inspect_state, sess.end_day, sess.pause,
        lambda: native.recall("Again."), lambda: native.build_messages_json("Again."), lambda: native.turn_counter,
    ):
        with pytest.raises(RuntimeError, match="session is closed"):
            use()


def in_thread(call) -> tuple[threading.Thread, list]:
    out: list = []

    def run() -> None:
        try:
            out.append(call())
        except Exception as e:
            out.append(e)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, out


def test_close_during_a_recall():
    for _ in range(3):
        emb = SlowEmbedder()
        sess = session(emb=emb)
        sess.store.write_item("The locker code is 4711.", src="U", owner="user", tier="durable", entities=["locker"])
        emb.slow = True
        th, out = in_thread(lambda: sess.recall("locker code"))
        assert emb.entered.wait(5)
        sess.close()
        del sess
        th.join(10)
        assert not th.is_alive() and len(out) == 1


def test_close_ends_a_paused_recall():
    sess = session()
    sess.store.write_item("The locker code is 4711.", src="U", owner="user", tier="durable", entities=["locker"])
    sess.pause()
    th, out = in_thread(lambda: sess.recall("locker code"))
    time.sleep(0.1)
    assert th.is_alive()
    sess.close()
    th.join(10)
    assert not th.is_alive() and isinstance(out[0], Exception)


@pytest.mark.parametrize("how", ["chat", "flush"])
def test_close_ends_a_running_request(how: str):
    with socket.create_server(("127.0.0.1", 0)) as srv:  # accepts and never answers
        srv.settimeout(10)
        llm = OpenAICompatibleClient(
            base_url=f"http://127.0.0.1:{srv.getsockname()[1]}", model="m", api_key="DUMMY", audit_path=None, timeout_s=30,
        )
        sess = session(llm=llm)
        if how == "flush":
            sess.ingest_turn("Turn A.")
        th, out = in_thread((lambda: sess._native_sess.chat("Hello.")) if how == "chat" else sess.flush)
        conn, _ = srv.accept()
        with conn:
            t0 = time.monotonic()
            sess.close()
            assert time.monotonic() - t0 < 10
            th.join(10)
            assert not th.is_alive() and time.monotonic() - t0 < 10
            assert isinstance(out[0], Exception)


# ---------------------------------------------------------------- write errors
def test_failed_writes_are_reported_with_each_reply():
    backend = Backend()
    sess = session(backend, window_k=0, ops=OpsConfig(evict_chunk=1, update_style_focus=False))
    ok = sess.chat("Turn A.")
    assert (ok.write_error_count, ok.last_write_error) == (0, "")
    backend.down = True
    sess.ingest_turn("Turn B.")
    with pytest.raises(Exception, match="503"):
        sess.drain()
    res = sess.chat("Turn C.")
    assert res.write_error_count >= 1 and "503" in res.last_write_error
    state = sess.inspect_state()
    assert state["write_error_count"] >= 1 and "503" in state["last_write_error"]
    sess.close()
