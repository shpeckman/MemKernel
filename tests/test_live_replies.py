"""Real replies of configs/default_128kb.json. Uses the paid DeepSeek API, so it only runs when asked:

    MEMKERNEL_LIVE_TESTS=1 DEEPSEEK_API_KEY=... python -m pytest tests/test_live_replies.py

One run is six short questions about invented facts. It needs no GPU and no local model.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from memkernel.config import MemKernelConfig
from memkernel.session import MemKernelSession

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


@pytest.fixture(scope="module")
def replies() -> dict[str, str]:
    cfg = MemKernelConfig.from_file(Path(__file__).resolve().parents[1] / "configs" / "default_128kb.json")
    cfg.retrieval.backend = "cpu_hash"
    cfg.llm.use_cache, cfg.llm.audit_path = False, None
    cfg.session.auto_sleep_enabled = False
    session = MemKernelSession.from_config(cfg, session_id="live-replies")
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
