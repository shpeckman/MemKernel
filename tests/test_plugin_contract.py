"""What integrations/dsh/src/client.ts reads from the replies of `memkernel serve`. Rename a field only together with it."""
from __future__ import annotations

import pytest

from memkernel.config import MemKernelConfig
from memkernel.serve import MemoryService

PROJECT = "/p/a"


@pytest.fixture
def service(tmp_path):
    running = MemoryService(MemKernelConfig.from_preset(64, provider="mock"), tmp_path / "data", commit_delay=60)
    yield running
    running.close()


def test_recall_marks_superseded_facts_and_reports_the_state(service):
    store = service.project(PROJECT).session.store
    old = store.write_item("The relay port is 7010.", src="U", owner="user", tier="durable", entities=["relay"])
    store.advance_day()
    store.supersede_items([old], "The relay port is 7020.", entities=["relay"])

    reply = service.handle("/v1/recall", {"project": PROJECT, "query": "relay port", "max_items": 8})
    assert {(i["text"], i["src"], i["superseded"]) for i in reply["items"]} == {
        ("The relay port is 7010.", "U", True), ("The relay port is 7020.", "U", False)}
    assert reply["profile"] == ["The relay port is 7020."]
    assert reply["failing"] is False
    assert service.handle("/v1/profile", {"project": PROJECT})["profile"] == ["The relay port is 7020."]


def test_writes_accept_what_the_plugin_sends(service):
    service.handle("/v1/ingest/turn", {"project": PROJECT, "user": "hi", "assistant": ""})
    service.handle("/v1/ingest/report", {"project": PROJECT, "task": "tool output of one agent turn", "text": "[read]\nok"})
    assert service.handle("/v1/state", {"project": PROJECT})["pending"] == 2
