"""Static code limits of the Python package (`memkernel audit`)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from memkernel import common
from memkernel.common import audit_elegance

PKG = Path(common.__file__).resolve().parent
MANY = 20


def test_elegance_red_lines():
    rep = audit_elegance()
    assert rep["ok"], f"Elegance audit failed: {rep['violations']}"
    assert set(rep["per_file"]) == {p.relative_to(PKG).as_posix() for p in PKG.rglob("*.py")}


@pytest.mark.parametrize("fname, code, expected", [
    ("store.py", "import re\nX = re.compile('a')", "store.py must not call re.*"),
    ("ops.py", "import re as r\nX = r.compile('a')", "ops.py must not call re.*"),
    ("session.py", "from re import compile as c\nX = c('a')", "session.py must not call re.*"),
    ("webui.py", "import re\n" + "re.compile('a')\n" * MANY, "total re.* calls"),
    ("new_module.py", "import re\n" + "re.compile('a')\n" * MANY, "total re.* calls"),
    ("llm.py", "X = 'STYLE_HINT'", "llm.py contains forbidden dynamic hint symbols"),
    ("ops.py", "x = 1\n" * 2500, "core 3-file lines"),
])
def test_audit_reports_planted_violations(tmp_path: Path, fname: str, code: str, expected: str):
    for p in PKG.glob("*.py"):
        shutil.copy(p, tmp_path)
    assert audit_elegance(tmp_path)["ok"]
    with open(tmp_path / fname, "a", encoding="utf-8") as f:
        f.write("\n" + code + "\n")
    rep = audit_elegance(tmp_path)
    assert not rep["ok"]
    assert len(rep["violations"]) == 1 and expected in rep["violations"][0]


def test_audit_reports_a_missing_core_file(tmp_path: Path):
    for p in PKG.glob("*.py"):
        shutil.copy(p, tmp_path)
    (tmp_path / "session.py").unlink()
    assert audit_elegance(tmp_path)["violations"] == ["core file session.py is missing"]
