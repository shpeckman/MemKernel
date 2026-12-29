"""Store files: old ones load unchanged, damaged or foreign ones are refused with a clear error."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.store import MemKernelStore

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
    st = _open(GOLDEN / f"{name}.npz", **{k: v for k, v in want["store"].items() if k in ("dim", "page_tokens")})
    st.save(tmp_path / "again.npz")
    again = MemKernelStore(CharTokenizer(), HashEmbedder(), None, config=st.cfg)
    again.load(tmp_path / "again.npz")
    for s in (st, again):
        assert (s.snapshot_hash(), _texts(s)) == (want["hash"], want["active"])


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
