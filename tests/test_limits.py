"""Limits that keep prompts short and model calls rare: the token budget of a read and the threshold for auto-sleep."""
from __future__ import annotations

import pytest

from memkernel.config import OpsConfig, SessionConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import MockLLMBackend
from memkernel.session import MemKernelSession
from memkernel.store import MemKernelStore

QUESTION = "At how many degrees does each kiln fire?"


def write_kilns(store: MemKernelStore, numbers: range) -> None:
    for i in numbers:
        fact = f"Kiln {i} fires at {900 + i} degrees{' and cools slowly' * (i % 4)}."
        store.write_item(fact, src="U", owner="user", tier="event", entities=[f"kiln {i}"])


# ------------------------------------------------------------------ Token budget of a read
@pytest.fixture(params=[False, True], ids=["coarse", "reranked"])
def kilns(request) -> MemKernelStore:
    cfg = StoreConfig(capacity_kb=128, use_reranker=request.param)
    store = MemKernelStore(CharTokenizer(), HashEmbedder(), LexReranker(), config=cfg)
    write_kilns(store, range(30))
    return store


def read_tokens(store: MemKernelStore, **options) -> list[int]:
    hits, trace = store.read(QUESTION, return_trace=True, **options)
    assert trace["use_reranker"] == store.cfg.use_reranker
    assert trace["used_tokens"] == sum(h.n_tokens for h in hits)
    return [h.n_tokens for h in hits]


def test_a_read_stays_within_its_token_budget(kilns: MemKernelStore):
    totals = []
    for budget in (100, 200, 400):
        tokens = read_tokens(kilns, token_budget=budget)
        assert len(tokens) > 1 and sum(tokens) <= budget
        totals.append(sum(tokens))
    assert totals[0] < totals[1] < totals[2]
    assert sum(read_tokens(kilns, token_budget=100_000)) > 400


def test_a_read_without_a_budget_uses_the_configured_one(kilns: MemKernelStore):
    limit = kilns.cfg.read_token_budget
    assert limit // 2 < sum(read_tokens(kilns)) <= limit < sum(read_tokens(kilns, token_budget=100_000))


def test_the_best_hit_is_cut_when_it_is_over_the_budget(kilns: MemKernelStore):
    [hit] = kilns.read(QUESTION, token_budget=20)
    assert hit.text.endswith(" [...]") and len(hit.text) == hit.n_tokens <= 20
    assert read_tokens(kilns, token_budget=1) == []  # no room for a cut text either


# ------------------------------------------------------------------ Auto-sleep
def make_session(**options) -> MemKernelSession:
    def answer(messages, kw):
        return {"ops": []} if kw.get("schema_name") else "Noted."

    return MemKernelSession(
        MockLLMBackend(handler=answer), CharTokenizer(), HashEmbedder(), LexReranker(),
        session_cfg=SessionConfig(model="m", window_k=1, auto_sleep_enabled=True, **options),
        store_cfg=StoreConfig(capacity_kb=64, use_reranker=False),
        ops_cfg=OpsConfig(evict_chunk=1, update_style_focus=False),
    )


def chat(session: MemKernelSession, turns: int) -> None:
    for i in range(turns):
        session.chat(f"turn {i}")
    session.drain()


def test_auto_sleep_waits_until_the_store_fills_up():
    threshold = 0.3
    session = make_session(auto_sleep_min_turns=2, auto_sleep_pressure=threshold)
    chat(session, 5)
    assert session.store.pressure() < threshold
    assert session.last_auto_sleep is None and session.cur_day == 1

    n = 0
    while session.store.pressure() < threshold:
        write_kilns(session.store, range(n, n + 1))
        n += 1
    chat(session, 1)
    assert session.last_auto_sleep is not None and session.cur_day == 2
    session.close()


def test_auto_sleep_waits_for_enough_turns_after_the_last_one():
    session = make_session(auto_sleep_min_turns=3, auto_sleep_pressure=0.0)
    days = []
    for _ in range(7):
        chat(session, 1)
        days.append(session.cur_day)
    assert days == [1, 1, 2, 2, 2, 3, 3]
    session.close()
