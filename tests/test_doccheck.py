"""Tests for facts from docs: writing, coverage, use in answers, and the check of docs against the code."""
from __future__ import annotations

import hashlib
import json
import subprocess
import warnings
from pathlib import Path

import pytest

from memkernel import cli
from memkernel.config import DocsConfig, StoreConfig
from memkernel.doccheck import SourceCheck, _defines, check_folders, coverage, literals, write_facts, write_folders
from memkernel.docs import DocIndex, FactFile, mentions, read_doc
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import LLMResponse, MockLLMBackend

DOC = """---
title: Player
description: Play a tone.
---
## Seeking
Call `Player#seek_to(time)` with at most 30 seconds.

## Volume
`Player#volume` is 100 by default.
"""


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], check=True, capture_output=True)


def _commit(root: Path, subject: str) -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", subject)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "sound"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "player.cr").write_text("class Player\n  def seek_to(time)\n  end\n  def volume\n    30 + 100\n  end\nend\n")
    (root / "guide.md").write_text(DOC)
    _commit(root, "first")
    return root


@pytest.fixture
def cfg(tmp_path: Path) -> DocsConfig:
    return DocsConfig(facts_dir=str(tmp_path / "facts"), facts=True)


def _llm(*, complete: bool = True) -> MockLLMBackend:
    """Writes one fact per section; when incomplete, the first try leaves out the 30 and 100."""
    def handler(msgs, kw):
        text = msgs[-1]["content"]
        gap = "not covered yet" in text
        if 'section "Seeking"' in text:
            return "- The limit of `Player#seek_to(time)` in sound is 30 seconds." if complete or gap else "- `Player#seek_to(time)` jumps in sound."
        return "- `Player#volume` in sound is 100 by default." if complete or gap else "- `Player#volume` is a level in sound."
    return MockLLMBackend(handler=handler)


def _doc(repo: Path):
    return read_doc(repo / "guide.md", repo)[0]


def _index(repo: Path, cfg: DocsConfig) -> DocIndex:
    cfg.roots = [str(repo)]
    return DocIndex(CharTokenizer(), HashEmbedder(), LexReranker(), cfg, StoreConfig(capacity_kb=64, use_reranker=False))


def test_a_name_is_only_mentioned_as_a_whole():
    assert mentions("waits 30 seconds", "30") and not mentions("waits 300ms", "30")
    assert mentions("`Regions.add(x)`", "Regions#add") and not mentions("calls add_rule", ".add")
    assert literals("Use `a_b` or `-`.\n```\nFoo::Bar.run_it 42 # note_this\n```") == ["a_b", "Foo::Bar", ".run_it", "42"]


def test_writes_facts_and_fills_the_gaps(repo, cfg):
    llm = _llm(complete=False)
    rep = write_facts(_doc(repo), llm, cfg)
    assert rep.n_sections == 2 and rep.n_facts == 4 and len(llm.calls) == 4
    cov = coverage(_doc(repo), FactFile.load(cfg.facts_dir, _doc(repo).id))
    assert cov.share == 1.0 and cov.n_facts == 4 and not cov.unwritten


def test_coverage_names_what_a_removed_fact_covered(repo, cfg):
    doc = _doc(repo)
    write_facts(doc, _llm(), cfg)
    known = FactFile.load(cfg.facts_dir, doc.id)
    known.facts[doc.section_key(*doc.sections[1])] = ["Something about sound."]
    cov = coverage(doc, known)
    assert cov.missing == ["Player#volume", "100"] and cov.share == 0.5


def test_only_changed_sections_are_written_again(repo, cfg):
    write_facts(_doc(repo), _llm(), cfg)
    llm = _llm()
    assert write_facts(_doc(repo), llm, cfg).n_sections == 0 and not llm.calls
    (repo / "guide.md").write_text(DOC.replace("is 100 by", "is now 100 by"))
    assert coverage(_doc(repo), FactFile.load(cfg.facts_dir, _doc(repo).id)).unwritten == ["Volume"]
    assert write_facts(_doc(repo), llm, cfg).n_sections == 1
    assert len(FactFile.load(cfg.facts_dir, _doc(repo).id).facts) == 2


def test_facts_with_made_up_code_are_dropped(repo, cfg):
    llm = MockLLMBackend(handler=lambda m, k: "- `Player#rewind_all` goes back to the start.\n- `Player#seek_to` jumps, `volume` is 100, 30 seconds.")
    rep = write_facts(_doc(repo), llm, cfg)
    assert rep.dropped and all("rewind_all" in f for f in rep.dropped)
    assert not any("rewind_all" in f for fs in FactFile.load(cfg.facts_dir, _doc(repo).id).facts.values() for f in fs)


def test_cut_off_replies_are_an_error(repo, cfg):
    class Cut:
        def chat(self, *a, **k):
            return LLMResponse(content="- half a fact about", model="m", finish_reason="length")
    with pytest.raises(RuntimeError, match="cut off"):
        write_facts(_doc(repo), Cut(), cfg)
    assert not FactFile.load(cfg.facts_dir, _doc(repo).id).facts


def test_answers_use_facts_and_fall_back_to_changed_sections(repo, cfg):
    write_facts(_doc(repo), _llm(), cfg)
    docs = _index(repo, cfg)
    got = docs.read("The limit of `Player#seek_to(time)` in sound")
    assert "- The limit of" in got.block and "Call `Player" not in got.block and got.loaded[0]["facts"] >= 1
    (repo / "guide.md").write_text(DOC.replace("at most 30", "at most 45"))
    got = docs.read("Player: Seeking")
    assert "at most 45 seconds" in got.block and "is 30 seconds" not in got.block
    assert docs.summary()["n_facts"] == 1
    cfg.facts = False
    assert _index(repo, cfg).summary()["n_facts"] == 0


def test_new_facts_are_picked_up_without_a_restart(repo, cfg):
    docs = _index(repo, cfg)
    assert docs.summary()["n_facts"] == 0
    write_facts(_doc(repo), _llm(), cfg)
    assert docs.refresh() and docs.summary()["n_facts"] == 2


def test_a_renamed_method_makes_the_doc_outdated(repo):
    (repo / "player.cr").write_text((repo / "player.cr").read_text().replace("seek_to", "seek_at"))
    (o,) = SourceCheck(repo).check(repo / "guide.md").outdated
    assert (o.name, o.why) == ("seek_to", "is removed by uncommitted changes")
    _commit(repo, "rename seek")
    (repo / "guide.md").write_text(DOC.replace("by default", "by default now"))
    _commit(repo, "fix a typo in the doc")  # a later edit elsewhere does not hide it
    (o,) = SourceCheck(repo).check(repo / "guide.md").outdated
    assert o.name == "seek_to" and o.line == 6 and "rename seek" in o.why and o.now == "seek_at"


@pytest.mark.parametrize("key", ["color.ui", "color.diff"])
def test_colored_git_output_does_not_hide_a_removal(repo, key):
    _git(repo, "config", key, "always")
    (repo / "player.cr").write_text((repo / "player.cr").read_text().replace("seek_to", "seek_at"))
    assert [o.now for o in SourceCheck(repo).check(repo / "guide.md").outdated] == ["seek_at"]
    _commit(repo, "rename seek")
    assert [o.now for o in SourceCheck(repo).check(repo / "guide.md").outdated] == ["seek_at"]


def test_code_in_nested_fences_is_not_prose():
    assert literals("````md\n```sh\nrun_it # note_this\n```\n````") == ["run_it"]


def test_names_the_code_never_had_or_lost_before_are_fine(repo):
    (repo / "guide.md").write_text(DOC + "\nWorks with `ffmpeg_tool`.\n")
    assert not SourceCheck(repo).check(repo / "guide.md").outdated
    (repo / "player.cr").write_text("class Player\n  def seek_at\n  end\n  def volume\n  end\nend\n")
    (repo / "guide.md").write_text(DOC.replace("Player#seek_to(time)", "Player#seek_at"))
    _commit(repo, "rename seek, doc too")
    (repo / "guide.md").write_text((repo / "guide.md").read_text() + "\n`seek_to` is the old name.\n")
    _commit(repo, "mention the old name")
    assert not SourceCheck(repo).check(repo / "guide.md").outdated


def test_a_longer_word_with_the_name_in_it_does_not_hide_a_removal(repo):
    code = (repo / "player.cr").read_text()
    (repo / "player.cr").write_text(code + "def rewind\nend\n")
    (repo / "guide.md").write_text(DOC + "\nThen `rewind`.\n")
    _commit(repo, "add rewind")
    (repo / "player.cr").write_text(code)
    _commit(repo, "drop rewind")
    (repo / "guide.md").write_text(DOC + "\nThen `rewind`.\n\nNo rewinding of `rewind_all` tapes.\n")
    _commit(repo, "write about tapes")
    (o,) = SourceCheck(repo).check(repo / "guide.md").outdated
    assert o.name == "rewind" and "drop rewind" in o.why


def test_changed_definitions_are_worth_a_look_moved_ones_are_not(repo):
    src = repo / "player.cr"
    src.write_text(src.read_text().replace("def seek_to(time)", "def seek_to(time, exact)"))
    state = SourceCheck(repo).check(repo / "guide.md")
    assert state.changed == ["seek_to (player.cr)"] and not state.outdated
    src.write_text("class Player\n  def volume\n    30 + 100\n  end\n\n  def seek_to(time)\n  end\nend\n")
    assert not SourceCheck(repo).check(repo / "guide.md").changed


def test_without_history_the_answer_is_unknown(tmp_path, cfg):
    (tmp_path / "guide.md").write_text(DOC)
    rep = check_folders([str(tmp_path)], cfg)
    assert rep["unknown"] and rep["docs"][0]["unknown"] and not rep["docs"][0]["outdated"]


def test_outdated_names_are_noted_in_answers_until_the_doc_is_fixed(repo, cfg):
    write_facts(_doc(repo), _llm(), cfg)
    (repo / "player.cr").write_text((repo / "player.cr").read_text().replace("seek_to", "seek_at"))
    _commit(repo, "rename seek")
    question = "The limit of `Player#seek_to(time)` in sound"
    docs = _index(repo, cfg)
    assert "[outdated:" not in docs.read(question).block
    check_folders([str(repo)], cfg)
    assert "[outdated: `seek_to` was removed in" in docs.read(question).block
    (repo / "guide.md").write_text(DOC.replace("seek_to", "seek_at"))
    check_folders([str(repo)], cfg)
    assert "[outdated:" not in docs.read("Player: Seeking").block


def test_command_reports_and_exit_codes(repo, cfg, tmp_path, capsys, monkeypatch):
    conf = tmp_path / "c.json"
    conf.write_text('{"docs": {"facts_dir": "%s"}}' % Path(cfg.facts_dir).as_posix())
    run = ["docs", "check", str(repo), "--config", str(conf)]
    assert cli.main(run) == 0 and "1 docs checked, 0 outdated names" in capsys.readouterr().out
    monkeypatch.setattr(cli, "build_llm_client", lambda _: _llm())
    assert cli.main(["docs", "facts", str(repo), "--config", str(conf)]) == 0
    assert "2 new facts from 2 sections" in capsys.readouterr().out
    assert cli.main(run) == 0 and "cover 100% of 1 docs" in capsys.readouterr().out
    (repo / "player.cr").write_text("class Player\n  def volume\n  end\nend\n")
    assert cli.main(run) == 1 and "guide.md\n  outdated, line 6: `seek_to`" in capsys.readouterr().out


def test_one_failing_doc_keeps_the_others(repo, cfg):
    (repo / "bad.md").write_text(DOC.replace("Player\n", "Broken\n"))
    ok = _llm()

    class Flaky:
        def chat(self, msgs, **k):
            if "bad.md" in msgs[-1]["content"]:
                raise RuntimeError("no answer")
            return ok.chat(msgs, **k)
    with pytest.raises(RuntimeError, match="no answer"):
        write_folders([str(repo)], Flaky(), cfg, say=lambda _: None)
    assert FactFile.load(cfg.facts_dir, _doc(repo).id).facts


def test_names_the_code_only_used_are_a_weaker_hint(repo, capsys):
    (repo / "ci.yml").write_text("run_mode: fast\n")
    (repo / "guide.md").write_text(DOC + "\nSet `run_mode`.\n")
    _commit(repo, "ci")
    (repo / "ci.yml").unlink()
    _commit(repo, "drop ci")
    state = SourceCheck(repo).check(repo / "guide.md")
    assert not state.outdated and [o.name for o in state.maybe] == ["run_mode"]


def test_projects_whose_folders_have_the_same_name_keep_their_own_facts(tmp_path, cfg):
    docs = []
    for place, text in (("one", DOC), ("two", DOC.replace("30 seconds", "45 seconds"))):
        root = tmp_path / place / "app"
        root.mkdir(parents=True)
        (root / "guide.md").write_text(text)
        docs.append(_doc(root))
        write_facts(docs[-1], _llm(), cfg)
    assert docs[0].id != docs[1].id
    assert all(FactFile.load(cfg.facts_dir, d.id).facts.keys() == d.fact_sections().keys() for d in docs)
    known = FactFile.load(cfg.facts_dir, docs[0].id)
    known.outdated = {"seek_to": "was removed in abc1234"}
    known.save(cfg.facts_dir, docs[0])
    assert not FactFile.of(cfg.facts_dir, docs[1]).outdated


@pytest.mark.parametrize("earlier", ["another folder", "version 1.4.0"])
def test_paid_facts_follow_a_doc(tmp_path, cfg, earlier):
    for place in ("one", "two"):
        (tmp_path / place / "app").mkdir(parents=True)
        (tmp_path / place / "app" / "guide.md").write_text(DOC)
    old, new = _doc(tmp_path / "one" / "app"), _doc(tmp_path / "two" / "app")
    write_facts(old, _llm(), cfg)
    if earlier == "version 1.4.0":  # its ids were a hash of the name, and it noted no unfinished sections
        path = FactFile.path(cfg.facts_dir, old.id)
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["unfinished"]
        path.unlink()
        name = hashlib.sha256(b"app/guide.md").hexdigest()[:8]
        FactFile.path(cfg.facts_dir, name).write_text(json.dumps({**data, "outdated": {"seek_to": "was removed"}}), encoding="utf-8")
    llm = _llm()
    assert write_facts(new, llm, cfg).n_sections == 0 and not llm.calls
    known = FactFile.load(cfg.facts_dir, new.id)
    assert known.facts.keys() == new.fact_sections().keys() and not known.outdated


@pytest.mark.parametrize("facts", [False, True])
@pytest.mark.parametrize("gone", [True, False])
def test_unused_notes_of_version_1_4_are_told_until_a_check(repo, cfg, facts, gone):
    """The old file may be about another doc of the same name, so its notes are not shown, but their loss is told."""
    old = FactFile.path(cfg.facts_dir, hashlib.sha256(b"sound/guide.md").hexdigest()[:8])
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"file": "sound/guide.md", "facts": {}, "outdated": {"seek_to": "was removed in abc1234"}}), encoding="utf-8")
    if gone:
        (repo / "player.cr").write_text((repo / "player.cr").read_text().replace("seek_to", "seek_at"))
        _commit(repo, "rename seek")
    cfg.facts = facts
    question = "The limit of `Player#seek_to(time)` in sound"
    told = r"outdated in sound/guide\.md: .*Run `memkernel docs check` once"
    with pytest.warns(UserWarning, match=told):
        assert "[outdated:" not in _index(repo, cfg).read(question).block
    write_facts(_doc(repo), _llm(), cfg)
    with pytest.warns(UserWarning, match=told):
        _index(repo, cfg)
    check_folders([str(repo)], cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ("[outdated: `seek_to`" in _index(repo, cfg).read(question).block) == gone
        write_facts(_doc(repo), _llm(), cfg)
        _index(repo, cfg)


def test_notes_of_version_1_4_on_names_the_doc_dropped_are_not_told(repo, cfg):
    old = FactFile.path(cfg.facts_dir, hashlib.sha256(b"sound/guide.md").hexdigest()[:8])
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"file": "sound/guide.md", "facts": {}, "outdated": {"rewind_all": "was removed"}}), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _index(repo, cfg)
    check_folders([str(repo)], cfg)
    assert [p.name for p in old.parent.iterdir()] == [old.name]  # a check without a result writes no file


def _cli(tmp_path: Path, cfg: DocsConfig, *args: str) -> int:
    conf = tmp_path / "c.json"
    conf.write_text(json.dumps({"docs": {"facts_dir": cfg.facts_dir}}))
    return cli.main(["docs", *args, "--config", str(conf)])


@pytest.mark.parametrize("intro, asked", [("# Player app", 0), ("Nothing to know here.", 1), ("```\n# Player app\n```", 1)])
def test_a_section_without_facts_is_finished(repo, cfg, tmp_path, monkeypatch, capsys, intro, asked):
    (repo / "guide.md").write_text(DOC.replace("---\n## Seeking", f"---\n{intro}\n\n## Seeking"))
    ok = _llm()
    llm = MockLLMBackend(handler=lambda m, k: "NONE" if 'section "introduction"' in m[-1]["content"] else ok.chat(m).content)
    monkeypatch.setattr(cli, "build_llm_client", lambda _: llm)
    assert _cli(tmp_path, cfg, "facts", str(repo)) == 0 and len(llm.calls) == 2 + asked
    assert _cli(tmp_path, cfg, "check", str(repo)) == 0, capsys.readouterr().out
    assert _cli(tmp_path, cfg, "facts", str(repo)) == 0 and len(llm.calls) == 2 + asked


def test_names_of_a_section_without_facts_are_missing(repo, cfg):
    ok = _llm()
    llm = MockLLMBackend(handler=lambda m, k: "NONE" if 'section "Volume"' in m[-1]["content"] else ok.chat(m).content)
    write_facts(_doc(repo), llm, cfg)
    cov = coverage(_doc(repo), FactFile.load(cfg.facts_dir, _doc(repo).id))
    assert not cov.unwritten and cov.missing == ["Player#volume", "100"]
    assert "Player#volume" in _index(repo, cfg).read("Player: Volume").block  # answers use its text


@pytest.mark.parametrize("first", ["empty", "unknown code", "gap replies cut off"])
def test_a_section_without_usable_facts_is_asked_again(repo, cfg, tmp_path, monkeypatch, capsys, first):
    def bad(msgs, kw):
        if first == "gap replies cut off":
            gap = "not covered yet" in msgs[-1]["content"]
            return LLMResponse(content="- The player makes some noise.", model="m", finish_reason="length" if gap else "stop")
        return "" if first == "empty" else "- `Player#rewind_all` goes back to the start."
    llm = MockLLMBackend(handler=bad)
    monkeypatch.setattr(cli, "build_llm_client", lambda _: llm)
    if first == "gap replies cut off":
        with pytest.raises(RuntimeError, match="cut off; split them: Seeking, Volume"):
            _cli(tmp_path, cfg, "facts", str(repo))
    else:
        assert _cli(tmp_path, cfg, "facts", str(repo)) == 0
    assert _cli(tmp_path, cfg, "check", str(repo)) == 1
    llm = _llm()
    assert _cli(tmp_path, cfg, "facts", str(repo)) == 0 and len(llm.calls) == 2
    # Without facts there is nothing to add to, so the whole section is asked for.
    assert all(("not covered yet" in c["messages"][-1]["content"]) == (first == "gap replies cut off") for c in llm.calls)
    assert _cli(tmp_path, cfg, "check", str(repo)) == 0, capsys.readouterr().out
    assert _cli(tmp_path, cfg, "facts", str(repo)) == 0 and len(llm.calls) == 2


def test_a_section_whose_names_others_cover_is_finished(repo, cfg):
    (repo / "guide.md").write_text(DOC + "\n## See also\nMore on `Player#volume` above.\n")
    ok = _llm()
    llm = MockLLMBackend(handler=lambda m, k: "NONE" if 'section "See also"' in m[-1]["content"] else ok.chat(m).content)
    assert write_facts(_doc(repo), llm, cfg).n_sections == 3
    n_calls = len(llm.calls)
    assert write_facts(_doc(repo), llm, cfg).n_sections == 0 and len(llm.calls) == n_calls


def test_a_name_that_many_sections_miss_counts_once(repo):
    text = "---\ntitle: T\ndescription: D.\n---\n" + "".join(f"## Part {i}\nCall `fetch_rows`.\n" for i in range(10))
    (repo / "guide.md").write_text(text)
    doc = _doc(repo)
    cov = coverage(doc, FactFile({k: ["Something about rows."] for k in doc.fact_sections()}))
    assert (cov.share, cov.n_literals, cov.missing) == (0.0, 1, ["fetch_rows"])


@pytest.mark.parametrize("problem", ["cut off", "no answer"])
def test_finished_sections_are_kept_when_another_one_fails(repo, cfg, problem):
    (repo / "guide.md").write_text(DOC.replace("## Volume", "## Bad\nThis one is long.\n\n## Volume"))
    ok = _llm()

    class Flaky:
        asked: list[str] = []

        def chat(self, msgs, **k):
            text = msgs[-1]["content"]
            self.asked.append(text.split('section "')[1].split('"')[0])
            if 'section "Bad"' not in text:
                return ok.chat(msgs, **k)
            if problem == "no answer":
                raise RuntimeError("no answer")
            return LLMResponse(content="- half a fact about", model="m", finish_reason="length")
    llm = Flaky()
    with pytest.raises(RuntimeError, match="Bad" if problem == "cut off" else "no answer"):
        write_facts(_doc(repo), llm, cfg)
    first = ["Seeking", "Bad", "Volume"] if problem == "cut off" else ["Seeking", "Bad"]
    assert llm.asked == first
    llm.asked.clear()
    with pytest.raises(RuntimeError):
        write_facts(_doc(repo), llm, cfg)
    assert "Seeking" not in llm.asked and "Bad" in llm.asked


def test_gaps_are_filled_after_a_failure(repo, cfg):
    """A section that was written before the failure is still asked for the names it leaves out."""
    ok = _llm(complete=False)

    class Flaky:
        def chat(self, msgs, **k):
            if 'section "Volume"' in msgs[-1]["content"]:
                raise RuntimeError("no answer")
            return ok.chat(msgs, **k)
    with pytest.raises(RuntimeError, match="no answer"):
        write_facts(_doc(repo), Flaky(), cfg)
    assert write_facts(_doc(repo), ok, cfg).n_sections == 2
    known = FactFile.load(cfg.facts_dir, _doc(repo).id)
    assert coverage(_doc(repo), known).share == 1.0 and not known.unfinished


@pytest.mark.parametrize("committed, edit", [(False, False), (False, True), (True, False)])
def test_moving_a_doc_does_not_hide_a_removed_name(repo, committed, edit):
    (repo / "player.cr").write_text((repo / "player.cr").read_text().replace("seek_to", "seek_at"))
    _commit(repo, "rename seek")
    (repo / "docs").mkdir()
    _git(repo, "mv", "guide.md", "docs/player.md")
    if edit:
        (repo / "docs" / "player.md").write_text(DOC + "\nMore to come.\n")
    if committed:
        _commit(repo, "move the doc")
    (o,) = SourceCheck(repo).check(repo / "docs" / "player.md").outdated
    assert o.name == "seek_to" and "rename seek" in o.why


@pytest.mark.parametrize("target, found", [
    ("history.cr", True), ("newsfeed.cr", True), ("license_check.cr", True), ("other.cr", True),
    ("CHANGELOG", False), ("history.json", False),
])
def test_code_may_live_in_files_named_like_a_changelog(repo, target, found):
    code = (repo / "player.cr").read_text()
    (repo / "player.cr").write_text(code.replace("seek_to", "seek_at"))
    (repo / target).write_text("def seek_to(time)\nend\n")
    assert (not SourceCheck(repo).check(repo / "guide.md").outdated) is found
    _commit(repo, "move seek")
    assert (not SourceCheck(repo).check(repo / "guide.md").outdated) is found


def test_names_in_a_very_large_source_file_are_found(repo):
    path = repo / "player.cr"
    path.write_text(path.read_text() + "# " + "x " * 1_050_000 + "\n")
    state = SourceCheck(repo).check(repo / "guide.md")
    assert not state.outdated and not state.maybe


def test_facts_tell_which_files_are_left_out(repo, cfg, tmp_path, monkeypatch, capsys):
    (repo / "plain.md").write_text("# No frontmatter\n")
    monkeypatch.setattr(cli, "build_llm_client", lambda _: _llm())
    assert _cli(tmp_path, cfg, "facts", str(repo)) == 0
    assert "1 files are not used for answers: sound/plain.md: no title" in capsys.readouterr().out


@pytest.mark.parametrize("line, want", [
    ("def old_one(a)", True), ("  old_one: float = 0.5", True), ("float old_one = 0.5f;", True),
    ("static void old_one(int a) {", True), ("size_t old_one(int a) const;", True), ("old_one = 3", True),
    ("return old_one(3)", False), ("x = old_one", False), ("call(old_one=3)", False), ("if old_one == 3", False),
])
def test_what_counts_as_a_definition(line, want):
    assert _defines(line, "old_one") is want
