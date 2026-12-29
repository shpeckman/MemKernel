"""What a full store lets go: the order of eviction, what stays, and when the store calls itself full."""
from __future__ import annotations

from collections import Counter

import pytest

from memkernel.config import OpsConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.llm import MockLLMBackend
from memkernel.ops import NightlyConsolidator
from memkernel.store import MemKernelStore


def _store(kb: int = 32, **cfg) -> MemKernelStore:
    return MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=kb, use_reranker=False, **cfg))


def _fill(st: MemKernelStore, n: int, what: str = "Printer", **kw) -> list[int]:
    return [st.write_item(f"{what} {i} stands in room {i + 100} next to the window.", entities=["rooms"], **kw) for i in range(n)]


# ---------------------------------------------------------------- order
ORDER = [
    {"history"},
    {"buffer U", "buffer T", "buffer A", "event A"},
    {"event T"},
    {"durable T", "core T"},
    {"event U"},
    {"durable A", "durable U of a tool"},
    {"durable U"},
    {"core U", "core A"},
]


def _one_of_each() -> tuple[MemKernelStore, dict[int, str]]:
    st = _store(128)
    st.write_style_focus("Short answers.")
    kinds = {}
    for name in sorted(set().union(*ORDER[1:]), key=len):
        tier, src = name.split()[:2]
        kinds[st.write_item(f"The {name} fact.", tier=tier, src=src, owner="tool" if "tool" in name else "user", entities=[name])] = name
    old = st.write_item("The lunch is at noon.")
    kinds[st.supersede_items([old], "The lunch is at one.", tier="durable")] = "durable U"
    kinds[old] = "history"
    return st, kinds


@pytest.mark.parametrize("allow_core", [True, False])
def test_the_whole_order_of_eviction(allow_core: bool):
    st, kinds = _one_of_each()
    order = ORDER if allow_core else ORDER[:-1]
    left = Counter(kinds.values())
    for group in order:
        for _ in range(sum(left[k] for k in group)):
            assert kinds[st._evict_one(allow_core=allow_core)] in group
    assert st._evict_one(allow_core=allow_core) is None  # the style note is never evicted
    assert st.build_profile_sections()["style_focus"] == "Short answers."


def test_tool_facts_do_not_push_out_what_the_user_said():
    st = _store(128)
    said = _fill(st, 60, "Meeting", tier="event")
    texts = [st.read_item_text(i) for i in said]
    _fill(st, 400, "Module", src="T", owner="tool", tier="durable")
    assert st.stats_counters["evictions"] > 100
    assert [st.read_item_text(i) for i in said] == texts
    _fill(st, 60, "Trip", tier="event")  # new events still find room
    assert sum(i["src"] == "U" for i in st.active_items()) == 120


# ---------------------------------------------------------------- what stays
def test_protected_items_and_the_style_note_stay():
    st = _store(32)
    st.write_style_focus("Short answers.")
    first = st.write_item("Assistant named a cafe.", src="A", owner="assistant", tier="event", entities=["cafe"])  # the first to go
    _fill(st, 200, protect={first})
    assert st.stats_counters["evictions"] > 0
    assert st.read_item_text(first) == "Assistant named a cafe."
    while (gone := st._evict_one(protect={first})) is not None:
        assert gone != first
    assert [i["text"] for i in st.active_items()] == ["Short answers.", "Assistant named a cafe."]


@pytest.mark.parametrize("water", [0.90, 0.60])
def test_sleep_empties_a_full_store_to_the_low_water_mark(water: float):
    st = _store(64, low_water_sleep=water)
    core = st.write_item("User is allergic to penicillin.", tier="core", entities=["allergy"])
    _fill(st, 300)
    assert st.pressure() > 0.95
    llm = MockLLMBackend(handler=lambda msgs, kw: {"ops": []})
    report = NightlyConsolidator(llm, OpsConfig(update_style_focus=False)).sleep(st, day=1)
    assert water - 0.05 < st.pressure() <= water
    assert report["evicted"] > 0 and report["reached_low_water"]
    assert st.read_item_text(core) == "User is allergic to penicillin."


# ---------------------------------------------------------------- a full entity table
def _fill_entities(st: MemKernelStore, n: int, start: int = 0, shared: tuple[str, ...] = ("orders",)) -> list[int]:
    return [st.write_item(f"Order {i} is ready.", entities=[*shared, f"client-{i}", f"parcel-{i}"]) for i in range(start, start + n)]


def test_a_store_calls_itself_full_before_it_loses_a_fact():
    st = _store(64)
    seen = []
    while st.stats_counters["evictions"] == 0:
        seen.append(st.pressure())
        _fill_entities(st, 1, start=len(seen))
    assert max(seen) > 0.95 and seen == sorted(seen)
    used = st.usage_report()
    assert max(used[k][0] / used[k][1] for k in ("pages", "index", "items", "edges")) > 0.95  # no room for more facts


def test_a_full_entity_table_gives_up_links_that_connect_nothing():
    st = _store(64)
    event = st._find_or_create_entity("deploy_7", is_event=True)
    first = st.write_item("The deploy failed.", entities=["vault", "client-x"], parent_event=event)
    n_ents = st.layout.E
    ids = _fill_entities(st, n_ents // 2 + 10)
    used = st.usage_report()
    assert st.stats_counters["evictions"] == 0 and used["ents"][0] > 0.95 * n_ents
    assert st.item_entities(first) == ["deploy_7"]
    assert all("orders" in st.item_entities(i) for i in ids)
    assert st.item_entities(ids[-1]) == ["orders", f"client-{len(ids) - 1}", f"parcel-{len(ids) - 1}"]
    assert st.item_entities(ids[0]) == ["orders"]  # the oldest link goes first
    st.verify_invariants()


def test_a_name_that_a_write_reuses_still_takes_up_its_place():
    st = _store(64)
    names = [f"client-{i}" for i in range(st.layout.E)]
    least = st.write_item("Parcel 0 is ready.", src="A", tier="event", entities=names[:1])
    second = st.write_item("Parcel 1 is ready.", src="T", entities=names[1:2])
    kept = {st.write_item(f"Parcels {i} and up are ready.", entities=names[i:i + 3]) for i in range(2, len(names), 3)}
    assert st.usage_report()["ents"][0] == st.layout.E and st.stats_counters["evictions"] == 0

    # The first eviction frees no entity, because the new text uses the same name again.
    new = st.write_item("Parcel 0 is lost.", entities=[names[0], "warehouse-9"], protect=kept)
    assert set(st.item_entities(new)) == {names[0], "warehouse-9"}
    assert {i["item_id"] for i in st.active_items()} == kept | {new} and st.stats_counters["evictions"] == 2
    assert new in (least, second) and st.usage_report()["ents"][0] == st.layout.E
    st.verify_invariants()


def test_a_full_entity_table_still_keeps_history():
    st = _store(64)
    old = st.write_item("The lunch is at noon.", entities=["lunch"])
    _fill_entities(st, st.layout.E // 2, shared=())
    assert st.pressure() > 0.95 and st.shadow_price() == 0.0
    st.supersede_items([old], "The lunch is at one.", entities=["lunch"])
    assert st.is_history_item(old)
    assert st.write_item("User hums.", tier="buffer") in {i["item_id"] for i in st.active_items()}


def test_low_water_frees_entities_before_facts():
    st = _store(64)
    ids = _fill_entities(st, st.layout.E // 2 + 10)
    assert st.evict_to_low_water(0.7) == 0
    assert 0.6 < st.pressure() <= 0.7 and len(st.active_items()) == len(ids)
    assert st.evict_to_low_water(0.2) > 0 and st.pressure() <= 0.2
    st.verify_invariants()
