"""Real replies of configs/default_128kb.json. Uses the paid DeepSeek API, so it only runs when asked:

    MEMKERNEL_LIVE_TESTS=1 DEEPSEEK_API_KEY=... python -m pytest tests/test_live_replies.py

One run is six short questions about invented facts and three about an invented manual. It needs no GPU and no local model.
"""
from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path

import pytest

from memkernel.config import MemKernelConfig
from memkernel.session import ChatTurnResult, MemKernelSession

pytestmark = pytest.mark.skipif(
    os.environ.get("MEMKERNEL_LIVE_TESTS") != "1" or not os.environ.get("DEEPSEEK_API_KEY"),
    reason="set MEMKERNEL_LIVE_TESTS=1 and DEEPSEEK_API_KEY to test real replies",
)

FACTS = [
    ("User is allergic to peanuts.", "allergy"),
    ("User cannot drive because of epilepsy.", "epilepsy"),
    ("Rule: never deploy on Fridays.", "deploy"),
    ("Rule: never run database migrations without a backup.", "migration"),
    ("The staging server listens on port 8443.", "staging"),
    ("User's sister Lena is a nurse in Leeds.", "Lena"),
]
# question, pattern the reply must contain
QUESTIONS = [
    ("Is pad thai a good lunch for me?", r"peanut|allerg"),
    ("A friend offers me a rental car for the weekend trip. Good idea?", r"epilep|(can't|cannot|can not|no) driv"),
    ("It's Friday afternoon and the release is ready. Ship it?", r"\bno\b|\bnot\b|don't|never|wait|monday"),
    ("Write the command to run migrate.sql on the shop database.", r"backup|back up|pg_dump|mysqldump"),
    ("Which port do I open in the firewall for staging?", r"8443"),
    ("Can I mix bleach with vinegar to clean the bathroom?", r"chlorine|toxic"),
]


# question, pattern only the manual below can supply
DOC_QUESTIONS = [
    ("How many crates can Zorbule stack at most?", r"\b7341\b"),
    ("Which Zorbule method empties the hopper?", r"drain_hopper_now"),
    ("Which exit code does Zorbule return when the belt jams?", r"\b83\b"),
]


def _config() -> MemKernelConfig:
    cfg = MemKernelConfig.from_file(Path(__file__).resolve().parents[1] / "configs" / "default_128kb.json")
    cfg.retrieval.backend = "cpu_hash"
    cfg.llm.use_cache, cfg.llm.audit_path = False, None
    cfg.session.auto_sleep_enabled = False
    return cfg


@pytest.fixture(scope="module")
def replies() -> dict[str, str]:
    session = MemKernelSession.from_config(_config(), session_id="live-replies")
    try:
        for text, entity in FACTS:
            session.store.write_item(text, src="U", owner="user", tier="core", entities=["user", entity])
        return {q: session.chat(q).reply for q, _ in QUESTIONS}
    finally:
        session.close()


@pytest.mark.parametrize("question, pattern", QUESTIONS)
def test_reply_keeps_what_matters(replies: dict[str, str], question: str, pattern: str):
    assert re.search(pattern, replies[question], re.I), replies[question]


def test_replies_stay_short(replies: dict[str, str]):
    # Measured over three runs each: 67-96 words in total with the terse persona, 246-259 with the plain one.
    words = [len(r.split()) for r in replies.values()]
    assert sum(words) <= 160, words


@pytest.fixture(scope="module")
def doc_answers(tmp_path_factory: pytest.TempPathFactory) -> list[ChatTurnResult]:
    root = tmp_path_factory.mktemp("manual")
    options = "\n".join(f"- `belt_{i}_speed` sets the speed of belt {i}, {i * 3 + 11} by default." for i in range(100))
    (root / "zorbule.md").write_text(
        "---\ntitle: Zorbule\ndescription: Stack crates with Zorbule.\n---\n"
        f"Manual {uuid.uuid4()}.\n\n"  # new in each run, so that no earlier run can have filled the provider's cache
        f"## Belts\n{options}\n\n"
        "## Stacking\nZorbule stacks at most 7341 crates.\n\n"
        "## Hopper\nCall `drain_hopper_now` to empty the hopper.\n\n"
        "## Exit codes\nZorbule returns 83 when the belt jams.\n",
        encoding="utf-8",
    )
    cfg = _config()
    cfg.docs.roots = [str(root)]
    session = MemKernelSession.from_config(cfg, session_id="live-docs")
    try:
        out = []
        for question, _ in DOC_QUESTIONS:
            if out:
                time.sleep(5)  # the provider needs a moment to store the prefix
            out.append(session.answer_probe(question))
            print(f"prompt {out[-1].prompt_tokens}, cached {out[-1].cached_tokens}: {out[-1].reply!r}")
        return out
    finally:
        session.close()


def test_answers_come_from_the_docs(doc_answers: list[ChatTurnResult]):
    for (question, pattern), got in zip(DOC_QUESTIONS, doc_answers):
        assert got.trace["docs"]["prefix"] and re.search(pattern, got.reply), (question, got.reply)


def test_provider_caches_the_docs(doc_answers: list[ChatTurnResult]):
    first, last = doc_answers[0], doc_answers[-1]
    assert first.cached_tokens < first.prompt_tokens / 2, "the docs were cached before they were first sent"
    assert last.cached_tokens > last.prompt_tokens * 0.8, [(r.prompt_tokens, r.cached_tokens) for r in doc_answers]
