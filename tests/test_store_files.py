"""Store files: old ones load unchanged, damaged or foreign ones are refused with a clear error."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.store import MemKernelStore

GOLDEN = Path(__file__).resolve().parent / "golden"  # written by v1.4.0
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
