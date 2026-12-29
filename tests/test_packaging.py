"""What pip builds from the source tree, and what the release script accepts as a finished package."""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = f"_native{sysconfig.get_config_var('EXT_SUFFIX')}"
WINDOWS_SUFFIX = ".cp312-win_amd64.pyd"
WINDOWS_DLLS = ["ggml-base.dll", "ggml-cpu.dll", "ggml.dll", "llama.dll"]


# ================================================================== pip and setup.py
@pytest.fixture
def source(tmp_path):
    """A copy of the source tree without any compiled file."""
    pytest.importorskip("setuptools", minversion="77.0")
    names = ["benchmarks", "configs", "cpp", "docs", "examples", "include", "memkernel", "scripts", "tests",
             "pyproject.toml", "setup.py", "MANIFEST.in", "README.md", "README.zh-CN.md", "CHANGELOG.md", "LICENSE"]
    skip = shutil.ignore_patterns("__pycache__", "*.so", "*.pyd", "*.dll", "*.dylib", "build", "*.egg-info")
    for name in filter(lambda n: (ROOT / n).exists(), names):
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, tmp_path / "src" / name, ignore=skip)
        else:
            shutil.copy2(ROOT / name, tmp_path / "src" / name)
    return tmp_path / "src"


def add_binaries(source: Path, *names: str) -> None:
    for name in names:
        (source / "memkernel" / name).write_bytes(b"compiled for this Python")


def build(source: Path, kind: str, **variables: str) -> subprocess.CompletedProcess:
    """Runs one hook of the build backend, as pip does. The file name is the last line of the output."""
    code = f"import sys; from setuptools import build_meta as b; print(b.build_{kind}(sys.argv[1]))"
    env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"} | variables
    return subprocess.run([sys.executable, "-c", code, source.parent], cwd=source, env=env, capture_output=True, text=True)


def run_without_site(code: str, *args, **kw) -> subprocess.CompletedProcess:
    """Runs `code` in a Python that does not see installed packages, so not an installed memkernel either."""
    return subprocess.run([sys.executable, "-S", "-c", code, *args], capture_output=True, text=True, **kw)


def test_wheel_holds_the_compiled_module(source):
    add_binaries(source, NATIVE, *(WINDOWS_DLLS if NATIVE.endswith(".pyd") else []))
    done = build(source, "wheel")
    assert done.returncode == 0, done.stderr
    wheel = source.parent / done.stdout.splitlines()[-1]
    assert not wheel.name.endswith("-none-any.whl")
    with zipfile.ZipFile(wheel) as zf:
        assert zf.read(f"memkernel/{NATIVE}") == b"compiled for this Python"
        assert "memkernel/store.py" in zf.namelist()


def test_wheel_without_the_compiled_module_is_refused(source):
    done = build(source, "wheel")
    assert done.returncode != 0
    assert "pip does not compile the C++ part" in done.stderr
    assert list(source.parent.glob("*.whl")) == []


def test_windows_wheel_holds_the_libraries_of_the_module(source):
    add_binaries(source, f"_native{WINDOWS_SUFFIX}", *WINDOWS_DLLS)
    done = build(source, "wheel", SETUPTOOLS_EXT_SUFFIX=WINDOWS_SUFFIX)
    assert done.returncode == 0, done.stderr
    with zipfile.ZipFile(source.parent / done.stdout.splitlines()[-1]) as zf:
        binaries = {n for n in zf.namelist() if n.endswith((".pyd", ".dll"))}
    assert binaries == {f"memkernel/{n}" for n in (f"_native{WINDOWS_SUFFIX}", *WINDOWS_DLLS)}


@pytest.mark.parametrize("missing", [["llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll"], ["ggml-cpu.dll"]])
def test_windows_wheel_without_the_libraries_is_refused(source, missing):
    add_binaries(source, f"_native{WINDOWS_SUFFIX}", *(set(WINDOWS_DLLS) - set(missing)))
    done = build(source, "wheel", SETUPTOOLS_EXT_SUFFIX=WINDOWS_SUFFIX)
    assert done.returncode != 0
    assert f"error: {', '.join(missing)} not found" in done.stderr and "pip install -e ." in done.stderr
    assert list(source.parent.glob("*.whl")) == []


@pytest.mark.parametrize("built_before", [True, False])
def test_editable_install_uses_the_module_in_the_source_tree(source, built_before):
    native = source / "memkernel" / NATIVE
    if built_before:
        native.write_bytes(b"compiled for this Python")
    done = build(source, "editable")
    assert done.returncode == 0, done.stderr
    native.write_bytes(b"compiled again after the install")
    site = source.parent / "site"
    with zipfile.ZipFile(source.parent / done.stdout.splitlines()[-1]) as zf:
        assert not [n for n in zf.namelist() if n.endswith((".so", ".pyd"))]
        zf.extractall(site)
    code = ("import sys, site, importlib.util; site.addsitedir(sys.argv[1]); "
            "print(*importlib.util.find_spec('memkernel').submodule_search_locations)")
    env = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "PYTHONPATH")}
    found = run_without_site(code, site, cwd=source.parent, env=env)
    assert found.returncode == 0, found.stderr
    assert (Path(found.stdout.strip()) / NATIVE).read_bytes() == b"compiled again after the install"


def test_sdist_can_be_built_and_tested(source):
    (source / "memkernel" / NATIVE).write_bytes(b"compiled for this Python")
    done = build(source, "sdist")
    assert done.returncode == 0, done.stderr
    with tarfile.open(source.parent / done.stdout.splitlines()[-1]) as tar:
        names = {n.split("/", 1)[1] for n in tar.getnames() if "/" in n}
    for path in ("cpp/CMakeLists.txt", "cpp/src/mk_store.cpp", "cpp/third_party/miniz/miniz.c", "cpp/tests/test_capi.c",
                 "include/memkernel.h", "setup.py", "tests/test_store.py", "benchmarks", "configs", "examples"):
        assert path in names, path
    assert not [n for n in names if n.endswith((".so", ".pyd", ".dll", ".pyc"))]


def test_import_without_the_compiled_module_says_what_is_missing(source):
    env = {**{k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}, "PYTHONPATH": str(source)}
    done = run_without_site("import memkernel", cwd=source.parent, env=env)
    assert done.returncode != 0
    assert "memkernel._native is missing" in done.stderr and "build cpp/" in done.stderr
    assert "circular import" not in done.stderr


# ================================================================== scripts/package_release.py
@pytest.fixture
def release():
    if sys.version_info < (3, 11):
        pytest.skip("the release script needs Python 3.11")
    spec = importlib.util.spec_from_file_location("package_release", ROOT / "scripts" / "package_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


on_linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads ELF files")


@on_linux
def test_openmp_runtime_is_shipped_and_not_expected_on_the_system(release, tmp_path, monkeypatch):
    monkeypatch.setattr(release, "needed", lambda binary: {"a.so": ["libgomp.so.1", "libc.so.6"]}.get(binary.name, []))
    monkeypatch.setattr(release, "loaded_from", lambda binary, name: Path("/system") / name)
    monkeypatch.setattr(release, "rpaths", lambda binary: ["$ORIGIN"])
    monkeypatch.setattr(release, "run", lambda *cmd, **kw: "")
    assert release.collect([tmp_path / "a.so"], tmp_path, cuda=False) == {"libgomp.so.1": Path("/system/libgomp.so.1")}

    (tmp_path / "a.so").touch()
    with pytest.raises(SystemExit, match="libgomp.so.1 is not bundled"):
        release.check_linkage(tmp_path, cuda=False)
    (tmp_path / "libgomp.so.1").touch()
    release.check_linkage(tmp_path, cuda=False)


@on_linux
def test_wheel_tag_names_the_newest_glibc_that_a_binary_needs(release, tmp_path, monkeypatch):
    symbols = {
        "a.so": "  0x0010:   Name: GLIBC_2.9  Flags: none\n  0x0020:   Name: GLIBC_2.38  Flags: none\n  Name: GLIBCXX_3.4.30",
        "b.so.1": "  0x0010:   Name: GLIBC_2.4  Flags: none\n",
    }
    monkeypatch.setattr(release, "run", lambda *cmd, **kw: symbols[Path(cmd[-1]).name])
    monkeypatch.setattr(release.platform, "machine", lambda: "x86_64")
    for name in symbols:
        (tmp_path / name).touch()
    assert release.platform_tag(tmp_path) == "manylinux_2_38_x86_64"


@on_linux
def test_openmp_runtime_is_shipped_with_its_licence(release, tmp_path):
    texts = ["libgomp/COPYING.RUNTIME", "libgomp/COPYING3", "libgomp/NOTICE"]
    metadata = tmp_path / "METADATA"
    original = "Name: memkernel\nLicense-Expression: MIT\nLicense-File: LICENSE\n\nMIT\n"
    metadata.write_text(original)
    release.declare_licenses(metadata, release.add_licenses(ROOT, tmp_path / "licenses", ["libllama.so.1"]))
    assert metadata.read_text() == original and not (tmp_path / "licenses").exists()
    (tmp_path / "libllama.so.1").touch()
    release.check_licenses(tmp_path)

    (tmp_path / "libgomp.so.1.0.0").touch()
    with pytest.raises(SystemExit, match="libgomp is packaged without its licence: COPYING.RUNTIME, COPYING3, NOTICE"):
        release.check_licenses(tmp_path)
    assert release.add_licenses(ROOT, tmp_path / "licenses", ["libllama.so.1", "libgomp.so.1"]) == texts
    release.check_licenses(tmp_path)
    assert "GNU GENERAL PUBLIC LICENSE" in (tmp_path / "licenses" / "libgomp" / "COPYING3").read_text()
    release.declare_licenses(metadata, texts)
    assert metadata.read_text().splitlines()[1:6] == [
        "License-Expression: MIT AND GPL-3.0-or-later WITH GCC-exception-3.1", *(f"License-File: {t}" for t in texts), "License-File: LICENSE"]
