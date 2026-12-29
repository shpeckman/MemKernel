"""Build, check and checksum MemKernel release assets (stdlib only, needs Python 3.11+).

Run it on the machine that built the binaries, with the Python the wheel is for (3.12):

    python scripts/package_release.py wheel                                 # memkernel-<ver>-cp312-cp312-<platform>.whl
    python scripts/package_release.py sdk --variant cpu                     # memkernel-<ver>-linux-x86_64-cpu.tar.gz
    python scripts/package_release.py sdk --variant cuda13-sm86_120-py312   # CUDA archive
    python scripts/package_release.py source                                # memkernel-<ver>.tar.gz
    python scripts/package_release.py check dist/*                          # linkage + install / compile / run
    python scripts/package_release.py checksums                             # SHA256SUMS.txt over every asset in dist/

Text files and Python sources always come from the committed HEAD, so nothing untracked (.env, data/,
runs/) can end up in an asset. Only the compiled binaries are read from the build directories.

External tools: git; pip (wheel only); readelf, strip, patchelf and ldd. `check` on an SDK archive also needs a C compiler.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
import zipfile
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = "linux-x86_64"
SELF = "$ORIGIN"
EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")
SDK_FILES = ["CHANGELOG.md", "LICENSE", "README.md", "configs", "examples", "include"]

# Libraries an asset may expect on the user's machine. Everything else has to be inside the asset.
SYSTEM_LIBS = re.compile(r"(ld-linux-x86-64|libc|libm|libdl|librt|libpthread|libstdc\+\+|libgcc_s)\.so\.\d+")
# Compiler runtimes that a system may lack: an asset gets the build machine's copy and these licence texts.
RUNTIME_LIBS = re.compile(r"libgomp\.so(\.\d+)+")
RUNTIME_LICENSE = "GPL-3.0-or-later WITH GCC-exception-3.1"
RUNTIME_LICENSE_DIR = "scripts/licenses/libgomp"
CUDA_LIBS = re.compile(r"lib(cudart|cublas|cublasLt|cuda)\.so\.\d+")


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def run(*cmd, **kw) -> str:
    """Run a command, stop on failure, return its stdout."""
    res = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, encoding="utf-8", errors="replace", **kw)
    if res.returncode != 0:
        fail(f"{' '.join(map(str, cmd))} exited with {res.returncode}\n{res.stdout}")
    return res.stdout


def version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


# ---------------------------------------------------------------- reading and fixing binaries
def needed(binary: Path) -> list[str]:
    """Names of the libraries a binary links to, exactly as recorded in it."""
    return re.findall(r"\(NEEDED\).*\[(.+)\]", run("readelf", "-dW", binary))


def rpaths(binary: Path) -> list[str]:
    return [p for m in re.findall(r"\((?:RUNPATH|RPATH)\).*\[(.*)\]", run("readelf", "-dW", binary)) for p in m.split(":")]


def glibc_needed(binary: Path) -> tuple[int, int]:
    """The oldest glibc that has every symbol version the binary asks for."""
    found = re.findall(r"\bName: GLIBC_(\d+)\.(\d+)", run("readelf", "-VW", binary))
    return max(((int(major), int(minor)) for major, minor in found), default=(2, 17))


def packaged_binaries(tree: Path) -> list[Path]:
    found = [p for p in sorted(tree.rglob("*")) if p.is_file() and not p.is_symlink() and re.fullmatch(r".+\.so(\.\d+)*", p.name)]
    return found or fail(f"no binaries in {tree}")


def platform_tag(tree: Path) -> str:
    """The wheel tag of the oldest system that can load every binary in `tree`."""
    return "manylinux_{}_{}_x86_64".format(*max(map(glibc_needed, packaged_binaries(tree))))


def copy_binary(src: Path, dst: Path, *paths: str) -> None:
    """Copy a binary and make it relocatable: drop symbols and look for libraries only in `paths`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    dst.chmod(0o755)
    run("strip", "--strip-unneeded", dst)
    run("patchelf", "--set-rpath", ":".join(paths), dst)


def loaded_from(binary: Path, name: str) -> Path:
    """The file that the loader of this machine uses for the library `name` of `binary`."""
    m = re.search(rf"^\s*{re.escape(name)} => (/.+) \(0x", run("ldd", binary), re.MULTILINE)
    return Path(m[1]) if m else fail(f"{binary} needs {name}, which is not installed here")


def collect(roots: list[Path], lib_dir: Path, cuda: bool) -> dict[str, Path]:
    """Every library to ship that `roots` need, directly or not: {name used by the linker: file}."""
    found: dict[str, Path] = {}
    queue = list(roots)
    while queue:
        binary = queue.pop()
        for name in needed(binary):
            if name in found or name in {r.name for r in roots}:
                continue
            if (lib_dir / name).is_file():
                found[name] = lib_dir / name
                queue.append(found[name])
            elif RUNTIME_LIBS.fullmatch(name):
                found[name] = loaded_from(binary, name)
                queue.append(found[name])
            elif not (SYSTEM_LIBS.fullmatch(name) or (cuda and CUDA_LIBS.fullmatch(name))):
                fail(f"{binary} needs {name}, which is neither in {lib_dir} nor an allowed system library")
    return dict(sorted(found.items()))


# ---------------------------------------------------------------- building assets
def export_head(dst: Path, *paths: str) -> None:
    """Unpack the committed files at HEAD (never the working tree) with LF line endings."""
    cmd = ["git", "-C", str(ROOT), "-c", "core.autocrlf=false", "archive", "--format=tar", "HEAD", *paths]
    data = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dst, filter="data")


def native_module(args) -> Path:
    path = args.native or ROOT / "memkernel" / f"_native{EXT_SUFFIX}"
    return path if path.is_file() else fail(f"{path} not found; build cpp/ with this Python first")


def core_library(args) -> Path:
    path = args.build_dir / "libmemkernel.so"
    return path if path.is_file() else fail(f"{path} not found; pass --build-dir")


def add_licenses(repo: Path, dst: Path, libraries: Iterable[str]) -> list[str]:
    """Copies the licence texts of the compiler runtimes among `libraries` to `dst` and returns their paths in it."""
    if not any(map(RUNTIME_LIBS.fullmatch, libraries)):
        return []
    texts = repo / RUNTIME_LICENSE_DIR
    shutil.copytree(texts, dst / texts.name)
    return sorted(f"{texts.name}/{p.name}" for p in texts.iterdir())


def declare_licenses(metadata: Path, files: list[str]) -> None:
    """Adds the licence of the bundled compiler runtimes, with its text `files`, to the METADATA of a wheel."""
    if not files:
        return
    added = f" AND {RUNTIME_LICENSE}" + "".join(f"\nLicense-File: {name}" for name in files)
    text, n = re.subn(r"^License-Expression: .+$", lambda m: m[0] + added, metadata.read_text(encoding="utf-8"), count=1, flags=re.MULTILINE)
    metadata.write_bytes(text.encode()) if n else fail(f"{metadata} has no License-Expression")


def build_wheel(args) -> Path:
    native = native_module(args)
    binaries = {native.name: native} | collect([native], args.llama_bin, cuda=False)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        export_head(tmp / "src")
        shutil.copy2(native, tmp / "src" / "memkernel")
        run(sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "-w", tmp, tmp / "src")
        tree = tmp / "tree"
        with zipfile.ZipFile(next(tmp.glob("*.whl"))) as zf:
            zf.extractall(tree)

        pkg = tree / "memkernel"
        for name, path in binaries.items():
            copy_binary(path, pkg / name, SELF)

        tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
        tag = f"{tag}-{tag}-{platform_tag(pkg)}"
        info = next(tree.glob("*.dist-info"))
        declare_licenses(info / "METADATA", add_licenses(tmp / "src", info / "licenses", binaries))
        (info / "WHEEL").write_bytes(f"Wheel-Version: 1.0\nGenerator: memkernel-release\nRoot-Is-Purelib: false\nTag: {tag}\n".encode())

        record = info / "RECORD"
        files = sorted(p for p in tree.rglob("*") if p.is_file() and p != record)
        rows = []
        for p in files:
            digest = base64.urlsafe_b64encode(hashlib.sha256(p.read_bytes()).digest()).rstrip(b"=").decode()
            rows.append(f"{p.relative_to(tree).as_posix()},sha256={digest},{p.stat().st_size}\n")
        rows.append(f"{record.relative_to(tree).as_posix()},,\n")
        record.write_bytes("".join(rows).encode())

        out = args.out / f"memkernel-{version()}-{tag}.whl"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in [*files, record]:
                zf.write(p, p.relative_to(tree).as_posix())
    return out


def build_sdk(args) -> Path:
    core, native = core_library(args), native_module(args)
    name = f"memkernel-{version()}-{PLATFORM}-{args.variant}"
    with tempfile.TemporaryDirectory() as td:
        top = Path(td) / name
        export_head(top, *SDK_FILES)
        copy_binary(core, top / "lib" / core.name, SELF)
        copy_binary(native, top / "python" / native.name, SELF, f"{SELF}/../lib")
        libraries = collect([core, native], args.llama_bin, cuda=args.variant.startswith("cuda"))
        export_head(Path(td) / "repo", RUNTIME_LICENSE_DIR)
        add_licenses(Path(td) / "repo", top / "licenses", libraries)
        for path in libraries.values():
            real = path.resolve()
            copy_binary(real, top / "lib" / real.name, SELF)
            for link in path.parent.iterdir():  # keep libggml.so -> libggml.so.1 -> libggml.so.1.3.0
                if link.is_symlink() and link.resolve() == real:
                    (top / "lib" / link.name).symlink_to(os.readlink(link))

        def anonymous(ti: tarfile.TarInfo) -> tarfile.TarInfo:
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = "root"
            return ti

        out = args.out / f"{name}.tar.gz"
        with tarfile.open(out, "w:gz") as tar:
            tar.add(top, name, filter=anonymous)
    return out


def build_source(args) -> Path:
    name = f"memkernel-{version()}"
    out = args.out / f"{name}.tar.gz"
    run("git", "-C", ROOT, "-c", "core.autocrlf=false", "archive", "--format=tar.gz", f"--prefix={name}/", "-o", out.resolve(), "HEAD")
    return out


def write_checksums(args) -> Path:
    assets = sorted(args.out.glob("memkernel-*"))
    if not assets:
        fail(f"no memkernel-* files in {args.out}")
    out = args.out / "SHA256SUMS.txt"
    out.write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in assets).encode())
    print(out.read_text(), end="")
    return out


# ---------------------------------------------------------------- checking finished assets
def check_linkage(tree: Path, cuda: bool) -> None:
    """Every library a packaged binary needs is in the package or an allowed system library."""
    for binary in packaged_binaries(tree):
        paths = rpaths(binary)
        if any(not (p == SELF or p.startswith(SELF + "/")) for p in paths):
            fail(f"{binary.name}: build path left in rpath {paths}")
        dirs = [binary.parent / p.replace(SELF, ".") for p in paths] or [binary.parent, tree / "lib"]
        deps = needed(binary)
        for dep in deps:
            bundled = any((d / dep).is_file() for d in dirs)
            if not (bundled or SYSTEM_LIBS.fullmatch(dep) or (cuda and CUDA_LIBS.fullmatch(dep))):
                fail(f"{binary.name}: {dep} is not bundled and not an allowed system library")
        print(f"  {binary.relative_to(tree).as_posix()}: {', '.join(deps)}  rpath={paths}")
        missing = [line.strip() for line in run("ldd", binary).splitlines() if "not found" in line]
        if missing:
            fail(f"{binary.name}: ldd: {missing}")


def check_licenses(tree: Path) -> None:
    """The licence texts of every packaged compiler runtime are in the package."""
    if not any(RUNTIME_LIBS.fullmatch(p.name) for p in packaged_binaries(tree)):
        return
    texts = ROOT / RUNTIME_LICENSE_DIR
    packaged = {p.name for p in tree.rglob(f"licenses/{texts.name}/*")}
    missing = sorted({p.name for p in texts.iterdir()} - packaged)
    if missing:
        fail(f"{texts.name} is packaged without its licence: {', '.join(missing)}")


def clean_env(cuda: bool) -> dict[str, str]:
    drop = {"PYTHONPATH", "PYTHONHOME"} | (set() if cuda else {"LD_LIBRARY_PATH"})
    return {k: v for k, v in os.environ.items() if k not in drop}


def check_wheel(wheel: Path, tmp: Path) -> None:
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(tmp / "tree")
    check_linkage(tmp / "tree", cuda=False)
    check_licenses(tmp / "tree")
    if not wheel.name.endswith(f"-{(tag := platform_tag(tmp / 'tree'))}.whl"):
        fail(f"{wheel.name}: the binaries need the platform tag {tag}")

    run(sys.executable, "-m", "venv", tmp / "venv")
    bin_dir = tmp / "venv" / "bin"
    kw = {"cwd": tmp, "env": clean_env(cuda=False)}
    run(bin_dir / "python", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", wheel, **kw)
    print(run(bin_dir / "memkernel", "layout", "--kb", "128", **kw))
    run(bin_dir / "memkernel", "audit", **kw)
    where = run(bin_dir / "python", "-c", "import memkernel._native as n; print(n.__file__)", **kw).strip()
    if not Path(where).resolve().is_relative_to((tmp / "venv").resolve()):
        fail(f"memkernel._native came from {where}")
    print(f"  imported {where}")


def check_sdk(archive: Path, tmp: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(tmp, filter="data")
    top = next(p for p in tmp.iterdir() if p.is_dir())
    cuda = "-cuda" in archive.name
    env = clean_env(cuda)
    check_linkage(top, cuda)
    check_licenses(top)

    # Compile the C ABI test the way a user of the archive would, against its header and library only.
    src, exe, lib = ROOT / "cpp" / "tests" / "test_capi.c", tmp / "test_capi", top / "lib"
    run("cc", "-std=c11", f"-I{top / 'include'}", src, f"-L{lib}", "-lmemkernel", "-lpthread", "-lm", f"-Wl,-rpath,{lib}", "-o", exe)
    print(" ", run(exe, cwd=tmp, env=env).strip())

    code = "import sys; sys.path.insert(0, sys.argv[1]); import _native; print(_native.__file__)"
    print("  imported", run(sys.executable, "-c", code, top / "python", cwd=tmp, env=env).strip())


def check(args) -> None:
    files = [Path(f).resolve() for pattern in args.files for f in (glob.glob(pattern) or [pattern])]
    for f in files:
        print(f"== {f.name} ({f.stat().st_size:,} bytes)", flush=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            if f.suffix == ".whl":
                check_wheel(f, Path(td))
            elif f"-{PLATFORM}-" in f.name:
                check_sdk(f, Path(td))
            else:
                fail(f"cannot check {f.name} on {PLATFORM}")
    print("all checks passed")


def check_version(args) -> None:
    """The version is written in three files; a release tag must match all of them."""
    ver = version()
    header = (ROOT / "include/memkernel.h").read_text(encoding="utf-8")
    init = (ROOT / "memkernel/__init__.py").read_text(encoding="utf-8")
    seen = {
        "memkernel/__init__.py __version__": re.search(r'^__version__ = "(.+)"', init, re.MULTILINE)[1],
        "include/memkernel.h MK_VERSION_STRING": re.search(r'MK_VERSION_STRING "(.+)"', header)[1],
        "include/memkernel.h MK_VERSION_MAJOR/MINOR/PATCH": ".".join(
            re.search(rf"MK_VERSION_{part}\s+(\d+)", header)[1] for part in ("MAJOR", "MINOR", "PATCH")),
    }
    if args.tag:
        seen["git tag"] = args.tag.removeprefix("v")
    wrong = [f"{where} is {got}, pyproject.toml is {ver}" for where, got in seen.items() if got != ver]
    if args.tag and wrong:
        fail("; ".join(wrong))
    for msg in wrong:  # only a warning before tagging, so that a half-done version bump does not block CI
        print(f"::warning::{msg}")
    print(f"version {ver}")


def print_notes(args) -> None:
    """The CHANGELOG.md section of the current version, as a first draft of the release notes."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## v{re.escape(version())}\b.*?\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    print(m[1].strip() if m else fail(f"CHANGELOG.md has no section for v{version()}"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", newline="\n", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("wheel", build_wheel), ("sdk", build_sdk), ("source", build_source), ("checksums", write_checksums)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--out", type=Path, default=ROOT / "dist", help="asset directory (default: dist/)")
        if name in ("wheel", "sdk"):
            p.add_argument("--build-dir", type=Path, default=ROOT / "build" / "linux", help="CMake build directory of cpp/")
            p.add_argument("--llama-bin", type=Path, help="directory with the llama.cpp shared libraries",
                           default=ROOT.parent / "llama.cpp" / "build-memkernel" / "bin")
            p.add_argument("--native", type=Path, help="compiled _native module (default: the one in memkernel/)")
        if name == "sdk":
            p.add_argument("--variant", required=True, help="cpu or cuda13-sm86_120-py312")
    p = sub.add_parser("check")
    p.set_defaults(fn=check)
    p.add_argument("files", nargs="+")
    p = sub.add_parser("version")
    p.set_defaults(fn=check_version)
    p.add_argument("--tag", help="release tag that must match, for example v1.2.0")
    sub.add_parser("notes").set_defaults(fn=print_notes)

    args = ap.parse_args()
    if hasattr(args, "out"):
        args.out.mkdir(parents=True, exist_ok=True)
    result = args.fn(args)
    if result:
        print(f"{result} ({result.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
