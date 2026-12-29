"""Store files: old ones load unchanged, damaged or foreign ones are refused with a clear error."""
from __future__ import annotations

import ctypes
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.store import NONE16, InvariantError, MemKernelStore, StoreError

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden"  # written by v1.4.0
EXPECTED = json.loads((GOLDEN / "expected.json").read_text(encoding="utf-8"))


def _open(path: Path, tok=None, emb=None, **overrides) -> MemKernelStore:
    return MemKernelStore.from_file(path, tok or CharTokenizer(), emb or HashEmbedder(), None, **overrides)


# ---------------------------------------------------------------- files of v1.4.0
def _texts(st: MemKernelStore) -> list[list[str]]:
    return sorted([i["text"], i["src"]] for i in st.active_items())


@pytest.mark.parametrize("name", EXPECTED)
def test_a_file_of_v14_loads_unchanged(name: str, tmp_path: Path):
    want = EXPECTED[name]
    st = _open(GOLDEN / f"{name}.npz")
    st.save(tmp_path / "again.npz")
    again = MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=st.cfg)
    again.load(tmp_path / "again.npz")
    for s in (st, again):
        assert (s.snapshot_hash(), _texts(s)) == (want["hash"], want["active"])


# ---------------------------------------------------------------- layout settings
LAYOUTS = [{"dim": 64}, {"dim": 160}, {"page_tokens": 32}, {"dim": 64, "page_tokens": 8}]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_file_opens_without_its_settings(layout: dict, tmp_path: Path):
    st = MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=64, **layout))
    st.write_item("User lives in Bruges.")
    st.save(tmp_path / "s.npz")
    for overrides in ({}, layout):
        assert _open(tmp_path / "s.npz", **overrides).snapshot_hash() == st.snapshot_hash()
    for name, value in layout.items():
        with pytest.raises(ValueError, match=f"saved with {name}={value}, not {name}={value * 2}"):
            _open(tmp_path / "s.npz", **{name: value * 2})
    other = MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=64))
    with pytest.raises(StoreError, match="another layout .*dim=.* than this store"):
        other.load(tmp_path / "s.npz")


def _library() -> Path:
    names = [("win", "memkernel.dll"), ("win/Release", "memkernel.dll"), ("macos", "libmemkernel.dylib"), ("linux", "libmemkernel.so")]
    found = [p for p in (ROOT / "build" / d / n for d, n in names) if p.exists()]
    if not found:
        pytest.skip("the C library is not built")
    return found[0]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_c_library_opens_a_file_without_its_settings(layout: dict, tmp_path: Path):
    MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=64, **layout)).save(tmp_path / "s.npz")
    lib = ctypes.CDLL(str(_library()))
    lib.mk_last_error.restype = ctypes.c_char_p
    lib.mk_store_from_file.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.mk_store_destroy.argtypes = [ctypes.c_void_p]
    store = ctypes.c_void_p()
    assert lib.mk_store_from_file(str(tmp_path / "s.npz").encode(), None, None, ctypes.byref(store)) == 0, lib.mk_last_error()
    lib.mk_store_destroy(store)


# ---------------------------------------------------------------- damaged files
@pytest.fixture
def saved(tmp_path: Path) -> Path:
    st = MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=32))
    for i, name in enumerate(["Bruges", "Ghent", "Ostend"]):
        st.write_item(f"User spent {i + 3} days in {name}.", entities=[name, "travel"])
    st.save(tmp_path / "s.npz")
    return tmp_path / "s.npz"


def _entries(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def _write_entries(path: Path, entries: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> None:
    with zipfile.ZipFile(path, "w", method) as z:
        for name, data in entries.items():
            z.writestr(name, data)


def _load_elsewhere(path: Path) -> subprocess.CompletedProcess:
    """Loads a file in a process of its own, which may hang or crash."""
    code = ("import sys\nfrom memkernel.config import StoreConfig\nfrom memkernel.embed import CharTokenizer, HashEmbedder\n"
            "from memkernel.store import MemKernelStore\n"
            "st = MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=32))\n"
            "try: st.load(sys.argv[1]); print('loaded')\nexcept Exception as e: print('refused:', e)\n")
    return subprocess.run([sys.executable, "-c", code, str(path)], cwd=ROOT, capture_output=True, text=True, timeout=20)


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_both_zip_methods_load(saved: Path, method: int):
    want = _open(saved).snapshot_hash()
    _write_entries(saved, _entries(saved), method)
    assert _open(saved).snapshot_hash() == want


def test_a_damaged_shape_is_refused(saved: Path):
    entries = _entries(saved)
    shape = entries["pages.npy"].index(b"'shape': (") + len(b"'shape': (")
    entries["pages.npy"] = entries["pages.npy"][:shape] + b"q" + entries["pages.npy"][shape + 1:]
    _write_entries(saved, entries)
    r = _load_elsewhere(saved)
    assert "refused: invalid .npy shape" in r.stdout, (r.returncode, r.stdout, r.stderr[-300:])


def test_a_stored_entry_with_a_wrong_size_is_refused(tmp_path: Path):
    _write_entries(tmp_path / "s.npz", {"pages.npy": b"abcd"}, zipfile.ZIP_STORED)
    raw = bytearray((tmp_path / "s.npz").read_bytes())
    central = raw.index(b"PK\x01\x02")
    raw[central + 24:central + 28] = (64 << 20).to_bytes(4, "little")  # says 64 MB, holds 4 bytes
    (tmp_path / "s.npz").write_bytes(raw)
    r = _load_elsewhere(tmp_path / "s.npz")
    assert "refused: corrupt ZIP entry size" in r.stdout, (r.returncode, r.stdout, r.stderr[-300:])


def test_no_flipped_bit_changes_a_store_unnoticed(saved: Path):
    good, rng = saved.read_bytes(), random.Random(5)
    want = _open(saved).snapshot_hash()
    st = MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=StoreConfig(capacity_kb=32))
    refused = 0
    for _ in range(400):
        bad, bit = bytearray(good), rng.randrange(len(good) * 8)
        bad[bit // 8] ^= 1 << bit % 8
        saved.write_bytes(bad)
        try:
            st.load(saved)
        except Exception:
            refused += 1
        else:
            assert st.snapshot_hash() == want, bit
    assert refused > 300


def _change(path: Path, change) -> None:
    """Rewrites a store file after `change(arrays, meta)`, with checksums that fit the new content."""
    with np.load(path) as d:
        arrays = {k: d[k].copy() for k in d.files}
    meta = json.loads(bytes(arrays["meta_json"]))
    change(arrays, meta)
    if "meta_json" in arrays:
        arrays["meta_json"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(path, **arrays)


def _set(array: str, field: str, row: int, value: int):
    def change(a, meta):
        a[array][field][row] = value
    return change


def _overlap(a, meta):
    used = np.flatnonzero(a["ents"]["flags"] & 1)
    a["ents"]["name_off"][used], a["ents"]["name_len"][used] = 0, meta["name_used"]


def _repeat_edge(a, meta):
    a["edges"][np.flatnonzero(a["edges"]["ent_id"] == NONE16)[0]] = a["edges"][0]


def _share_page(a, meta):
    a["items"]["head_page"][1] = a["items"]["head_page"][0]


def _lose_page(a, meta):
    a["pages"][-1, 3] = 1


DAMAGE = {
    "short array": (lambda a, m: a.update(edges=a["edges"][:-3]), RuntimeError, "size mismatch for edges"),
    "missing array": (lambda a, m: a.pop("idx_vecs"), RuntimeError, "missing required array: idx_vecs"),
    "missing meta": (lambda a, m: a.pop("meta_json"), RuntimeError, "missing required array: meta_json"),
    "token count": (_set("items", "n_tokens", 0, 1), InvariantError, "token count mismatch"),
    "page count": (_set("items", "n_pages", 0, 9), InvariantError, "page/token count mismatch"),
    "shared page": (_share_page, InvariantError, "shared or cyclic"),
    "page out of range": (_set("items", "head_page", 0, 60000), InvariantError, "page id out of range"),
    "lost page": (_lose_page, InvariantError, "orphan"),
    "item status": (_set("items", "status", 0, 7), InvariantError, "unknown item status"),
    "item id": (_set("items", "item_id", 0, 5000), InvariantError, "does not match its slot"),
    "item source": (_set("items", "meta", 0, 3), InvariantError, "unknown item source"),
    "item kind": (_set("items", "kind", 0, 9), InvariantError, "source or kind"),
    "index slot": (_set("idx_meta", "item_id", 0, 20), InvariantError, "inactive item"),
    "index count": (_set("items", "n_index", 0, 0), InvariantError, "n_index mismatch"),
    "name offset": (_set("ents", "name_off", 0, 10 ** 6), InvariantError, "name slice"),
    "overlapping names": (_overlap, InvariantError, "names overlap"),
    "canonical entity": (_set("ents", "canonical_id", 0, 90), InvariantError, "canonical_id"),
    "entity degree": (_set("ents", "degree", 0, 40), InvariantError, "degree mismatch"),
    "dangling edge": (_set("edges", "item_id", 0, 20), InvariantError, "dangling edge"),
    "repeated edge": (_repeat_edge, InvariantError, "duplicate edge"),
    "used names": (lambda a, m: m.update(name_used=10 ** 6), InvariantError, "name_used"),
    "style item": (lambda a, m: m.update(style_item_id=5000), InvariantError, "style item id"),
    "first day": (lambda a, m: m.update(first_day=2 ** 31 - 1), InvariantError, "day out of range"),
}


@pytest.mark.parametrize("what", DAMAGE)
def test_a_file_with_wrong_content_is_refused(saved: Path, what: str):
    st = _open(saved)
    before = st.snapshot_hash()
    change, error, message = DAMAGE[what]
    _change(saved, change)
    with pytest.raises(error, match=message):
        st.load(saved)
    assert st.snapshot_hash() == before


# ---------------------------------------------------------------- other models than those that wrote the file
class ShiftedTokenizer(CharTokenizer):
    """Has another vocabulary, so it reads stored tokens as other characters."""

    def encode(self, text, *a, **kw):
        return [i + 1 for i in super().encode(text, *a, **kw)]

    def decode(self, ids, *a, **kw):
        return super().decode([max(1, int(i)) - 1 for i in ids], *a, **kw)


class BrokenTokenizer(CharTokenizer):
    def decode(self, ids, *a, **kw):
        raise ValueError("id out of range")


class CountingEmbedder(HashEmbedder):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.texts: list[str] = []

    def embed_docs(self, texts, *a, **kw):
        self.texts += texts
        return super().embed_docs(texts, *a, **kw)


FACTS = [f"Printer {i} stands in room {100 + i} next to the {w}." for i, w in enumerate(
    "kitchen garage library workshop balcony cellar attic hallway office laboratory".split())]


def _facts_file(tmp_path: Path) -> Path:
    st = MemKernelStore(CharTokenizer(), HashEmbedder(), None)
    st.write_items(FACTS)
    st.save(tmp_path / "facts.npz")
    return tmp_path / "facts.npz"


def _found(st: MemKernelStore) -> int:
    return sum(st.read(f, max_items=1, record_hits=False)[0].text == f for f in FACTS)


def test_another_tokenizer_is_refused(tmp_path: Path):
    path = _facts_file(tmp_path)
    with pytest.raises(StoreError, match="another tokenizer"):
        _open(path, tok=ShiftedTokenizer())
    with pytest.raises(StoreError, match="cannot read the stored texts.*id out of range"):
        _open(path, tok=BrokenTokenizer())
    assert _found(_open(path)) == len(FACTS)


def test_a_newer_format_is_refused(tmp_path: Path):
    path = _facts_file(tmp_path)
    _change(path, lambda arrays, meta: meta.update(format=99))
    with pytest.raises(StoreError, match="newer version"):
        _open(path)


def test_the_same_embedder_checks_two_texts_once(tmp_path: Path):
    path, emb = _facts_file(tmp_path), CountingEmbedder()
    st = _open(path, emb=emb)
    before = st.snapshot_hash()
    assert _found(st) == len(FACTS)
    assert emb.texts == [FACTS[0], FACTS[-1]] and st.snapshot_hash() == before


def test_another_embedder_embeds_the_facts_again(tmp_path: Path):
    path = _facts_file(tmp_path)
    st = _open(path, emb=HashEmbedder(seed=5))
    vecs = st.idx_vecs.copy()
    assert _found(st) == len(FACTS) and st.stats_counters["reembedded"] == len(FACTS)
    fresh = MemKernelStore(CharTokenizer(), HashEmbedder(seed=5), None)
    fresh.write_items(FACTS)
    assert (st.idx_vecs == fresh.idx_vecs).all() and not (st.idx_vecs == vecs).all()
    st.save(path)
    again = _open(path, emb=HashEmbedder(seed=5))
    assert _found(again) == len(FACTS) and again.stats_counters["reembedded"] == len(FACTS)


def test_facts_written_before_the_first_read_do_not_hide_old_vectors(tmp_path: Path):
    st = _open(_facts_file(tmp_path), emb=HashEmbedder(seed=5))
    st.write_item("The scanner is broken.")
    assert _found(st) == len(FACTS) and st.stats_counters["reembedded"] == len(FACTS) + 1


def test_a_wrong_model_does_not_lock_a_v14_file(tmp_path: Path):
    """Files of v1.4.0 have no checksums. Garbage texts must not get some, or the right model would be refused."""
    want, path = EXPECTED["default_128"], tmp_path / "s.npz"
    wrong = _open(GOLDEN / "default_128.npz", tok=ShiftedTokenizer(), emb=HashEmbedder(seed=5))
    wrong.save(path)
    assert _texts(_open(path)) == want["active"]
    wrong.read("printer")
    wrong.save(path)
    right = _open(path)
    assert right.read("Which printer stands in room 105?")[0].text.startswith("Printer 5 ")
    right.save(path)
    assert _texts(_open(path)) == want["active"]


def test_a_v14_file_gets_checksums_once_its_vectors_fit(tmp_path: Path):
    st = _open(GOLDEN / "default_128.npz")
    st.read("printer")
    st.save(tmp_path / "s.npz")
    with pytest.raises(StoreError, match="another tokenizer"):
        _open(tmp_path / "s.npz", tok=ShiftedTokenizer())
