"""The Python store refuses arguments that it would otherwise misread, and always ends its transactions."""
from __future__ import annotations

import threading

import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.store import ItemOwner, ItemSrc, ItemTier, MemKernelStore, as_owner, as_src, as_tier


@pytest.fixture
def st() -> MemKernelStore:
    return MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=32, use_reranker=False))


def test_names_and_numbers_of_the_enums():
    for convert, kind in ((as_src, ItemSrc), (as_owner, ItemOwner), (as_tier, ItemTier)):
        for m in kind:
            assert [convert(v) for v in (m, int(m), m.name, m.name.lower(), f" {m.name.lower()} ")] == [m] * 5
            assert all(type(convert(v)) is kind for v in (m, int(m), m.name))


@pytest.mark.parametrize(("field", "value", "names"), [
    ("src", "user", "U, T, A"), ("owner", "usr", "user, assistant, other, tool"), ("tier", "durabel", "core, durable, event, buffer")])
def test_a_misspelled_name_is_refused(st: MemKernelStore, field: str, value: str, names: str):
    old = st.write_item("User lives in Ghent.")
    before = st.snapshot_hash()
    for write in (lambda **kw: st.write_item("User lives in Bruges.", **kw), lambda **kw: st.write_items(["User lives in Bruges."], **kw),
                  lambda **kw: st.supersede_items([old], "User lives in Bruges.", **kw)):
        with pytest.raises(ValueError, match=f"unknown {field} '{value}', use one of: {names}"):
            write(**{field: value})
    assert st.snapshot_hash() == before


def test_one_string_is_no_list(st: MemKernelStore):
    old = st.write_item("User lives in Ghent.")
    before = st.snapshot_hash()
    for write in (lambda: st.write_item("The port is 80.", entities="svc"), lambda: st.write_items(["The port is 80."], entities="svc"),
                  lambda: st.supersede_items([old], "The port is 80.", entities="svc"),
                  lambda: st.write_tool_output("The port is 80.", entities="svc")):
        with pytest.raises(TypeError, match="entities must be a list"):
            write()
    with pytest.raises(TypeError, match="texts must be a list"):
        st.write_items("abc")
    assert st.snapshot_hash() == before
    assert st.item_entities(st.write_item("The port is 80.", entities=("svc",))) == ["svc"]


def _free_for_others(st: MemKernelStore) -> bool:
    got: list[float] = []
    t = threading.Thread(target=lambda: got.append(st.pressure()), daemon=True)
    t.start()
    t.join(5)
    return bool(got)


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, ValueError])
def test_any_interruption_rolls_a_transaction_back(st: MemKernelStore, error: type[BaseException]):
    before = st.snapshot_hash()
    with pytest.raises(error), st.transaction():
        st.write_item("User lives in Ghent.")
        raise error
    assert _free_for_others(st) and st.snapshot_hash() == before


def test_a_closed_generator_rolls_its_transaction_back(st: MemKernelStore):
    def steps():
        with st.transaction():
            yield st.write_item("User lives in Ghent.")

    before, gen = st.snapshot_hash(), steps()
    next(gen)
    gen.close()
    assert _free_for_others(st) and st.snapshot_hash() == before
