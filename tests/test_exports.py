"""The compiled libraries export their public functions and nothing else."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "build" / "linux" / "libmemkernel.so"

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("nm") is None, reason="reads ELF symbols with nm")


def exported(library: Path) -> set[str]:
    out = subprocess.run(["nm", "-D", "--defined-only", library], capture_output=True, text=True, check=True).stdout
    return {line.split()[-1].split("@")[0] for line in out.splitlines()}


def test_c_library_exports_exactly_the_header():
    if not CORE.is_file():
        pytest.skip(f"{CORE} is not built")
    header = (ROOT / "include" / "memkernel.h").read_text(encoding="utf-8")
    declared = set(re.findall(r"^MK_API\b[^;(]*?\b(mk_\w+)\s*\(", header, re.MULTILINE))
    assert len(declared) >= 56
    assert exported(CORE) == declared


def test_python_module_exports_only_its_init_function():
    from memkernel import _native

    assert exported(Path(_native.__file__)) == {"PyInit__native"}
