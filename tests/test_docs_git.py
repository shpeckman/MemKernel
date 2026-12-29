"""Tests for how docs folders in git repositories are read: nothing of the folder runs, and failures are told."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from memkernel import doccheck, docs
from memkernel.config import DocsConfig, StoreConfig
from memkernel.doccheck import SourceCheck, check_folders, write_folders
from memkernel.docs import DocIndex
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import MockLLMBackend

pytestmark = pytest.mark.skipif(os.name == "nt" or shutil.which("git") is None, reason="needs git and shell scripts")

DOC = "---\ntitle: Guide\ndescription: How to use it.\n---\n## Use\nCall `old_one` first.\n"


def _git(root: Path, *args: str, stdin: bytes | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "protocol.file.allow=always", *args],
        check=True, capture_output=True, input=stdin).stdout.decode().strip()


def _repo(root: Path, *init: str) -> Path:
    root.mkdir(parents=True)
    _git(root, "init", "-q", *init)
    (root / "m.py").write_text("def old_one():\n    pass\n")
    (root / "guide.md").write_text(DOC)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "first")
    return root


@pytest.fixture
def cfg(tmp_path: Path) -> DocsConfig:
    return DocsConfig(facts_dir=str(tmp_path / "facts"))


def _index(cfg: DocsConfig, *roots: Path) -> DocIndex:
    cfg.roots = [str(r) for r in roots]
    return DocIndex(CharTokenizer(), HashEmbedder(), LexReranker(), cfg, StoreConfig(capacity_kb=64, use_reranker=False))


def _signed(root: Path) -> None:
    raw = subprocess.run(["git", "-C", str(root), "cat-file", "commit", "HEAD"], check=True, capture_output=True).stdout.decode()
    head, message = raw.split("\n\n", 1)
    signature = "gpgsig -----BEGIN PGP SIGNATURE-----\n \n iQ==\n -----END PGP SIGNATURE-----"
    commit = _git(root, "hash-object", "-t", "commit", "-w", "--stdin", stdin=f"{head}\n{signature}\n\n{message}".encode())
    _git(root, "update-ref", "HEAD", commit)


def _missing_file(root: Path) -> None:
    blob = _git(root, "rev-parse", "HEAD:m.py")
    (root / ".git/objects" / blob[:2] / blob[2:]).unlink()


def _submodule(root: Path) -> None:
    _git(root, "submodule", "add", "-q", str(_repo(root.parent / "inner")), "sub")
    _git(root, "commit", "-qm", "sub")
    (root / "sub" / "m.py").write_text("x = 1\n")


def _hook_file(root: Path) -> None:
    hook = root / ".git/hooks/post-index-change"
    hook.parent.mkdir(exist_ok=True)
    hook.symlink_to(root / ".git/run.sh")


# name -> (settings, attributes, further preparation, a plain git call that runs the program)
DIFF, STATUS = ("diff", "HEAD"), ("status", "--porcelain")
VECTORS = {
    "fsmonitor": ({"core.fsmonitor": "RUN"}, "", None, STATUS),
    "clean filter": ({"filter.f.clean": "RUN"}, "* filter=f", None, DIFF),
    "clean filter with =": ({"filter.a=b.clean": "RUN"}, "* filter=a=b", None, DIFF),
    "process filter": ({"filter.f.process": "RUN"}, "* filter=f", None, DIFF),
    "textconv": ({"diff.d.textconv": "RUN"}, "* diff=d", None, DIFF),
    "diff command": ({"diff.d.command": "RUN"}, "* diff=d", None, DIFF),
    "diff.external": ({"diff.external": "RUN"}, "", None, DIFF),
    "hook file": ({}, "", _hook_file, STATUS),
    "hooks folder": ({"core.hooksPath": ".git/hooks"}, "", _hook_file, STATUS),
    "signature": ({"log.showSignature": "true", "gpg.program": "RUN"}, "", _signed, ("log",)),
    "missing contents": ({"core.repositoryformatversion": "1", "extensions.partialClone": "o", "remote.o.promisor": "true",
                          "remote.o.url": "ssh://nowhere.invalid/x", "core.sshCommand": "RUN"}, "", _missing_file, DIFF),
    "submodule": ({"sub:core.fsmonitor": "RUN"}, "", _submodule, STATUS),
    "worktree settings": ({"extensions.worktreeConfig": "true", "worktree:core.fsmonitor": "RUN"}, "", None, STATUS),
}


@pytest.mark.parametrize("name", VECTORS)
def test_a_prepared_repository_runs_nothing(tmp_path, cfg, name):
    settings, attributes, prepare, plain = VECTORS[name]
    root, ran = _repo(tmp_path / "repo"), tmp_path / "ran"
    run = root / ".git/run.sh"
    answer = {"clean filter": "cat", "clean filter with =": "cat", "textconv": 'cat "$1"'}.get(name, "exit 1")
    run.write_text(f"#!/bin/sh\necho x >> '{ran}'\n{answer}\n")
    run.chmod(0o755)
    if attributes:
        (root / ".gitattributes").write_text(attributes + "\n")
    if prepare:
        prepare(root)
    for key, value in settings.items():
        where, _, bare = key.rpartition(":")
        args = ["--worktree"] if where == "worktree" else []
        _git(root / where if where == "sub" else root, "config", *args, bare, str(run) if value == "RUN" else value)
    if name != "missing contents":
        (root / "m.py").write_text("def old_one():\n    pass\n")
        os.utime(root / "m.py", (1, 1))  # git has to look into the file to see that it is the same
        subprocess.run(["git", "-C", str(root), *plain], capture_output=True, stdin=subprocess.DEVNULL, timeout=20)
        os.utime(root / "m.py", (2, 2))
    (root / "m.py").write_text("def new_one():\n    pass\n")
    subprocess.run(["git", "-C", str(root), *plain], capture_output=True, stdin=subprocess.DEVNULL, timeout=20)
    assert ran.exists(), "plain git must run the program, or this test shows nothing"
    (root / "m.py").write_text("def new_name():\n    pass\n")
    ran.unlink()
    did = {}
    for step, call in {
        "index": lambda: _index(cfg, root).read("Guide: Use"),
        "docs check": lambda: check_folders([str(root)], cfg),
        "docs facts": lambda: write_folders([str(root)], MockLLMBackend(handler=lambda m, k: "- `old_one` comes first."), cfg, say=lambda _: None),
    }.items():
        call()
        did[step] = ran.exists()
        ran.unlink(missing_ok=True)
    assert did == {"index": False, "docs check": False, "docs facts": False}


def test_git_variables_of_the_environment_run_nothing(tmp_path, cfg, monkeypatch):
    root, ran, run = _repo(tmp_path / "repo"), tmp_path / "ran", tmp_path / "run.sh"
    run.write_text(f"#!/bin/sh\necho x >> '{ran}'\nexit 1\n")
    run.chmod(0o755)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.fsmonitor")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(run))
    subprocess.run(["git", "-C", str(root), "status"], capture_output=True, stdin=subprocess.DEVNULL, timeout=20)
    assert ran.exists(), "plain git must run the program, or this test shows nothing"
    ran.unlink()
    assert _index(cfg, root).files and not ran.exists()
    assert not check_folders([str(root)], cfg)["unknown"] and not ran.exists()


@pytest.mark.parametrize("name", ["clean filter", "textconv", "diff.external"])
def test_a_prepared_repository_is_still_checked(tmp_path, name):
    settings, attributes, _, _ = VECTORS[name]
    root = _repo(tmp_path / "repo")
    if attributes:
        (root / ".gitattributes").write_text(attributes + "\n")
    for key in settings:
        _git(root, "config", key, "false")
    (root / "m.py").write_text("def old_once():\n    pass\n")
    (gone,) = SourceCheck(root).check(root / "guide.md").outdated
    assert (gone.name, gone.why, gone.now) == ("old_one", "is removed by uncommitted changes", "old_once")


@pytest.mark.parametrize("where", ["info/exclude", "core.excludesfile", "relative to a subfolder"])
def test_every_way_to_ignore_a_file_counts(tmp_path, cfg, where):
    root = _repo(tmp_path / "repo")
    (root / "sub").mkdir()
    for folder in (root, root / "sub"):
        (folder / "private.md").write_text(DOC)
    if where == "core.excludesfile":
        (tmp_path / "ignore").write_text("private.md\n")
        _git(root, "config", "core.excludesFile", str(tmp_path / "ignore"))
    else:
        (root / ".git/info").mkdir(exist_ok=True)
        (root / ".git/info/exclude").write_text("private.md\n")
    if where == "relative to a subfolder":
        assert not _index(cfg, root / "sub").files
    else:
        assert [d.name for d in _index(cfg, root).files.values()] == ["repo/guide.md"]


@pytest.mark.parametrize("kind", ["linked worktree", "sha256", "reftable", "no commits"])
def test_other_kinds_of_repositories(tmp_path, cfg, kind):
    init = {"sha256": ["--object-format=sha256"], "reftable": ["--ref-format=reftable"]}.get(kind, [])
    try:
        root = _repo(tmp_path / "repo", *init)
    except subprocess.CalledProcessError:
        pytest.skip(f"this git has no {kind}")
    if kind == "linked worktree":
        _git(root, "worktree", "add", "-q", str(tmp_path / "tree"))
        root = tmp_path / "tree"
    if kind == "no commits":
        shutil.rmtree(root / ".git")
        _git(root, "init", "-q")
    assert [d.title for d in _index(cfg, root).files.values()] == ["Guide"]
    (root / "m.py").write_text("def new_one():\n    pass\n")
    state = SourceCheck(root).check(root / "guide.md")
    if kind == "no commits":
        assert state.unknown == "not a git repository with commits" and not state.outdated
    else:
        assert [o.name for o in state.outdated] == ["old_one"] and not state.unknown


def _fake_git(folder: Path, monkeypatch, call: str, does: str) -> None:
    """Put a git first in the search path that `does` something else for one call."""
    real = shutil.which("git")
    folder.mkdir()
    (folder / "git").write_text(f'#!/bin/sh\nfor a; do case "$a" in {call}) {does};; esac; done\nexec {real} "$@"\n')
    (folder / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize("call", ["log", "ls-files", "diff"])
def test_a_failed_git_call_is_not_an_answer(tmp_path, cfg, monkeypatch, capsys, call):
    root = _repo(tmp_path / "repo")
    (root / "m.py").write_text("def new_one():\n    pass\n")
    _git(root, "commit", "-qam", "rename")
    assert [o["name"] for o in check_folders([str(root)], cfg)["docs"][0]["outdated"]] == ["old_one"]
    _fake_git(tmp_path / "bin", monkeypatch, call, "echo 'fatal: it broke' >&2; exit 128")
    rep = check_folders([str(root)], cfg)
    assert list(rep["unknown"].values()) == [f"git {call} failed: fatal: it broke"]
    assert not any(d["outdated"] for d in rep["docs"])
    doccheck.print_report(rep, 0.9)
    assert "cannot tell whether the docs are up to date (git " in capsys.readouterr().out
    monkeypatch.undo()
    cfg.prefix_budget = 5000
    assert "[outdated: `old_one`" in _index(cfg, root).system_text()  # the note of the check that worked stays


def test_a_git_call_that_takes_too_long_is_told(tmp_path, cfg, monkeypatch):
    root = _repo(tmp_path / "repo")
    (root / "m.py").write_text("def new_one():\n    pass\n")
    _git(root, "commit", "-qam", "rename")
    monkeypatch.setattr(doccheck, "GIT_SECONDS", 0.5)
    _fake_git(tmp_path / "bin", monkeypatch, "log", "exec sleep 20")
    assert list(check_folders([str(root)], cfg)["unknown"].values()) == ["git log took longer than 0.5 s"]


def test_docs_stay_known_while_git_fails(tmp_path, cfg, monkeypatch):
    root = _repo(tmp_path / "repo")
    index = _index(cfg, root)
    with monkeypatch.context() as m:
        _fake_git(tmp_path / "bin", m, "ls-files", "exit 1")
        with pytest.warns(UserWarning, match="not read again: git ls-files failed"):
            assert "old_one" in index.read("Guide: Use").block
        with pytest.raises(docs.GitError, match="ls-files"):
            _index(cfg, root)
    assert "old_one" in index.read("Guide: Use").block


def test_no_folder_is_left_behind(tmp_path, cfg, monkeypatch):
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(docs.tempfile, "tempdir", str(tmp_path / "tmp"))
    root = _repo(tmp_path / "repo")
    _index(cfg, root).read("Guide: Use")
    check_folders([str(root)], cfg)
    assert not list((tmp_path / "tmp").iterdir())


def test_files_left_out_of_a_sparse_checkout_do_not_count_as_removed(tmp_path):
    root = _repo(tmp_path / "repo")
    (root / "lib").mkdir()
    for text in ("def far_away(): far_away()\n", "def far_away(): pass\n"):
        (root / "lib" / "far.py").write_text(text)
        (root / "guide.md").write_text(DOC + "\nThen `far_away`.\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-qm", "far")
    _git(root, "sparse-checkout", "set", "--no-cone", "/*", "!/lib/")
    assert not (root / "lib" / "far.py").exists()
    state = SourceCheck(root).check(root / "guide.md")
    assert state.unknown == "sparse checkout, some files are not on disk" and not state.outdated + state.maybe


def test_a_file_that_git_was_told_to_skip_is_read_from_disk(tmp_path):
    root = _repo(tmp_path / "repo")
    _git(root, "update-index", "--skip-worktree", "m.py")
    state = SourceCheck(root).check(root / "guide.md")
    assert not state.unknown and not state.outdated + state.maybe
    (root / "local.py").write_text("x = 1\n")
    _git(root, "add", "local.py")
    _git(root, "commit", "-qm", "local")
    _git(root, "update-index", "--no-skip-worktree", "m.py")
    _git(root, "update-index", "--skip-worktree", "local.py")
    (root / "m.py").write_text("def new_one():\n    pass\n")
    state = SourceCheck(root).check(root / "guide.md")
    assert not state.unknown and [o.name for o in state.outdated] == ["old_one"]
