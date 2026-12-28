"""Facts from Markdown docs, and two checks that need no LLM.

- `write_facts` has an LLM turn each new or changed section into facts, then asks again for what they left out.
- `coverage` tells which names, code and numbers of a doc its facts do not mention.
- `SourceCheck` tells which names a doc uses that the code no longer has, from the git history.
"""
from __future__ import annotations

import difflib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from . import common as C
from .config import DocsConfig
from .docs import Doc, FactFile, _git, _markdown_files, mentions, read_doc, repository, split_sections, words

FACTS_SYS = """Turn a section of documentation into facts for a search index. Write one fact per line and nothing else.
- Cover everything a reader could ask about: every type, method, option, default, limit, key, event, error and rule.
- Each fact stands alone: name the library and the subject, never "it" or "this section". At most 45 words.
- Copy names, signatures, numbers and code exactly, code in backticks. When there is a code example, include the essential call.
- Add nothing the section does not say."""
GAP_ROUNDS = 2
NOT_SOURCE = (".md", ".markdown", ".rst", ".adoc", ".txt", ".html", ".lock", ".svg", ".cast")
HISTORY_DOCS = ("changelog", "license", "history", "news", "releases")
DEFINING = frozenset(
    "def fun func function fn class struct module enum record macro alias annotation lib type interface trait "
    "property getter setter union namespace typedef".split()
)
DATA = (".yml", ".yaml", ".json", ".toml", ".sh", ".fish", ".ps1", ".bat", ".cfg", ".ini")  # their keys are no API
MAX_SOURCE_BYTES = 2_000_000


# ---------------------------------------------------------------- What a text names
def _split_code(text: str) -> tuple[list[str], list[str], list[str]]:
    """Split Markdown into (inline code, prose lines, lines of code blocks)."""
    inline: list[str] = []
    prose: list[str] = []
    block: list[str] = []
    fence = ""
    for ln in text.splitlines():
        mark = ln.lstrip()[:3]
        if mark in ("```", "~~~") and fence in ("", mark):
            fence = "" if fence else mark
        elif fence:
            block.append(ln)
        else:
            parts = ln.split("`")
            inline += [p.strip() for p in parts[1:-1:2] if p.strip()]
            prose.append(" ".join(parts[::2]) if len(parts) % 2 else ln)
    return inline, prose, block


def literals(text: str) -> list[str]:
    """Return the inline code, names and numbers in `text` that facts about it should mention."""
    inline, prose, block = _split_code(text)
    names = C._RE_CODE_NAME.findall("\n".join(prose + [ln.split(" #", 1)[0] for ln in block if ln.lstrip()[:1] != "#"]))
    return list(dict.fromkeys(s for s in inline + names if len(s) > 1 and words(s)))


def _lacking(text: str, facts: Iterable[str]) -> list[str]:
    have = "\n".join(facts)
    return [s for s in literals(text) if not mentions(have, s)]


@dataclass
class Coverage:
    n_literals: int = 0
    missing: list[str] = field(default_factory=list)
    n_facts: int = 0
    unwritten: list[str] = field(default_factory=list)  # headings of sections without up-to-date facts

    @property
    def share(self) -> float:
        return 1.0 - len(self.missing) / self.n_literals if self.n_literals else 1.0


def coverage(doc: Doc, known: FactFile) -> Coverage:
    """Compare a doc with its up-to-date facts. A name counts as covered by any fact of the same doc."""
    out, facts, texts = Coverage(), [], []
    for heading, text in doc.sections:
        got = known.facts.get(doc.section_key(heading, text))
        if got:
            facts += got
            texts.append(text)
        else:
            out.unwritten.append(heading or "(introduction)")
    out.n_facts = len(facts)
    out.n_literals = sum(len(literals(t)) for t in texts)
    out.missing = list(dict.fromkeys(m for t in texts for m in _lacking(t, facts)))
    return out


# ---------------------------------------------------------------- Writing facts
@dataclass
class FactsReport:
    n_sections: int = 0
    n_facts: int = 0
    dropped: list[str] = field(default_factory=list)  # facts naming code that the doc does not have
    prompt_tokens: int = 0
    completion_tokens: int = 0


def write_facts(doc: Doc, llm: Any, cfg: DocsConfig, *, model: Optional[str] = None) -> FactsReport:
    """Write facts for the sections of `doc` that have none yet, and forget those of text that is gone."""
    rep, known = FactsReport(), FactFile.load(cfg.facts_dir, doc.id)
    keys = {doc.section_key(h, t): (h, t) for h, t in doc.sections}
    before = known.facts
    known.facts = {k: f for k, f in before.items() if k in keys}
    new = {k: v for k, v in keys.items() if k not in known.facts}
    rep.n_sections = len(new)
    allowed = {w.lower() for w in words("\n".join([doc.name, doc.title, doc.description, *(t for _, t in doc.sections)]))}

    def ask(heading: str, text: str, more: str = "") -> list[str]:
        r = llm.chat(
            [{"role": "system", "content": FACTS_SYS},
             {"role": "user", "content": f'File {doc.name}, document "{doc.title}", section "{heading or "introduction"}":\n\n{text}{more}'}],
            model=model, max_tokens=4000, temperature=0.0, tag="doc_facts",
        )
        rep.prompt_tokens += r.prompt_tokens
        rep.completion_tokens += r.completion_tokens
        if r.finish_reason == "length":
            raise RuntimeError(f"{doc.name}: the facts of section \"{heading}\" were cut off; split the section")
        facts = []
        for ln in r.content.splitlines():
            fact = C.clean_text(ln.strip().removeprefix("- "))
            if len(fact) <= 10 or fact.startswith("```"):
                continue
            made_up = [w for code in _split_code(fact)[0] for w in words(code) if w.lower() not in allowed]
            (rep.dropped if made_up else facts).append(fact)
        return facts

    for key, (heading, text) in new.items():
        known.facts[key] = ask(heading, text)
    for _ in range(GAP_ROUNDS):
        all_facts = [f for fs in known.facts.values() for f in fs]
        gaps = [(k, *new[k], m) for k in new if (m := _lacking(new[k][1], all_facts))]
        for key, heading, text, missing in gaps:
            got = known.facts[key]
            got += [f for f in ask(heading, text, (
                "\n\n---\nFacts already written:\n" + "\n".join(got) + "\n\n---\nThese are not covered yet: "
                + ", ".join(f"`{m}`" for m in missing)
                + "\nWrite only the additional facts needed to cover them, several per fact where they belong together. "
                "Skip names that are only made up for an example. Write NONE if nothing is left."
            )) if f not in got]
    known.facts = {k: f for k, f in known.facts.items() if f}
    rep.n_facts = sum(len(known.facts.get(k, [])) for k in new)
    if known.facts != before:
        known.save(cfg.facts_dir, doc)
    return rep


# ---------------------------------------------------------------- Docs against source code
@dataclass
class Outdated:
    """A name a doc uses that the code no longer has."""

    name: str
    line: int
    why: str  # "was removed in <commit> (<day>, <subject>)"
    now: str = ""  # a similar name the same commit added

    def note(self) -> str:
        return self.why + (f"; maybe now `{self.now}`" if self.now else "")


@dataclass
class DocState:
    outdated: list[Outdated] = field(default_factory=list)
    maybe: list[Outdated] = field(default_factory=list)  # gone too, but the code only used the name, never defined it
    changed: list[str] = field(default_factory=list)  # definitions edited after the doc's last commit
    unknown: str = ""  # why the check could not run


class SourceCheck:
    """Compares docs with the code of one git repository, as it is on disk."""

    def __init__(self, top: Path):
        self.top = top
        self.unknown = ""
        if not _git(top, "rev-parse", "HEAD").strip():
            self.unknown = "not a git repository with commits"
        elif _git(top, "rev-parse", "--is-shallow-repository").strip() == "true":
            self.unknown = "shallow clone, the history is missing"
        self._only_source = ["--", ".", *(f":(exclude,glob)**/*{s}" for s in NOT_SOURCE),
                             *(f":(exclude,icase,glob)**/{s}*" for s in HISTORY_DOCS)]
        self._names: set[str] = set()
        self._removed: dict[str, Optional[tuple[str, str, bool]]] = {}
        self._diffs: dict[str, dict[str, set[str]]] = {}
        if self.unknown:
            return
        for name in _git(top, "ls-files", "-coz", "--exclude-standard").split("\0"):
            path = top / name
            if not name or name.lower().endswith(NOT_SOURCE) or path.name.lower().startswith(HISTORY_DOCS):
                continue
            try:
                if path.is_file() and path.stat().st_size <= MAX_SOURCE_BYTES and b"\0" not in (raw := path.read_bytes()):
                    self._names.update(words(raw.decode("utf-8", "replace")))
            except OSError:
                continue
            self._names.update(words(name))

    def check(self, path: Path) -> DocState:
        """Return what in the doc at `path` no longer fits the code."""
        if self.unknown:
            return DocState(unknown=self.unknown)
        state, text = DocState(), path.read_text(encoding="utf-8", errors="replace")
        where = self._used_names(text)
        gone = [n for n in where if n not in self._names]
        with ThreadPoolExecutor(8) as ex:
            found = list(ex.map(lambda n: self._removal(n, path), gone))
        for n, r in zip(gone, found):
            if r:
                (state.outdated if r[2] else state.maybe).append(Outdated(n, where[n], r[0], r[1]))
        rel = path.relative_to(self.top).as_posix()
        base = _git(self.top, "log", "-1", "--format=%H", "--", rel).strip()
        if base and not _git(self.top, "status", "--porcelain", "--", rel).strip():
            changed = self._changed_definitions(base)
            state.changed = [f"{n} ({', '.join(sorted(changed[n]))})" for n in where if n in changed]
        return state

    @staticmethod
    def _used_names(text: str) -> dict[str, int]:
        """Return each name in the code of a doc, with the line it is on first."""
        out: dict[str, int] = {}
        inline, _, block = _split_code(text)
        code = {w for s in inline for w in words(s)} | {w for s in C._RE_CODE_NAME.findall("\n".join(block)) for w in words(s)}
        code = {w for w in code if len(w) > 2 and not w[0].isdigit()}
        for n, ln in enumerate(text.splitlines(), 1):
            for w in words(ln):
                if w in code:
                    out.setdefault(w, n)
        return out

    def _removal(self, name: str, doc: Path) -> Optional[tuple[str, str, bool]]:
        """Return why `name` is gone, what may replace it and whether it was defined, or None if the code never had it."""
        if name not in self._removed:
            self._removed[name] = self._find_removal(name)
        got = self._removed[name]
        if got is None:
            return None
        commit = got[0]
        rel = doc.relative_to(self.top).as_posix()
        written = _git(self.top, "log", "--format=%H", f"-S{name}", "--", rel).split()
        if not written:
            return None  # new in the doc, so written about code that was already gone
        if commit and (written[0] == commit or not self._is_before(written[0], commit)):
            return None  # the doc took the name up after the removal: on purpose, or another thing
        if not commit:
            return "is removed by uncommitted changes", got[1], got[2]
        return "was removed in " + _git(self.top, "log", "-1", "--format=%h (%as, %s)", commit).strip(), got[1], got[2]

    def _find_removal(self, name: str) -> Optional[tuple[str, str, bool]]:
        commit = ""
        if _git(self.top, "grep", "-lw", "-e", name, "HEAD", *self._only_source).strip():
            diff = _git(self.top, "diff", "-U0", "HEAD", *self._only_source).splitlines()
        else:
            commit = _git(self.top, "log", "-1", "--format=%H", "--pickaxe-regex", f"-S\\b{name}\\b", *self._only_source).strip()
            if not commit:
                return None
            diff = _git(self.top, "show", "--format=", "-U0", commit, *self._only_source).splitlines()
        defined, file = False, ""
        for ln in diff:
            if ln.startswith("--- "):
                file = ln[6:]
            elif ln[:1] == "-" and not file.endswith(DATA):
                defined = defined or _defines(ln[1:], name)
        added = {w for ln in diff if ln[:1] == "+" and ln[:3] != "+++" for w in _defined(ln[1:])}
        return commit, next(iter(difflib.get_close_matches(name, sorted(added & self._names), 1, 0.6)), ""), defined

    def _is_before(self, a: str, b: str) -> bool:
        return _git(self.top, "merge-base", a, b).strip() == a

    def _changed_definitions(self, base: str) -> dict[str, set[str]]:
        """Return the names whose defining line differs from `base`, with the files."""
        if base not in self._diffs:
            before: dict[tuple[str, str], set[str]] = {}
            after: set[str] = set()
            file = ""
            for ln in _git(self.top, "diff", "--no-renames", "-U0", base, *self._only_source).splitlines():
                if ln.startswith("--- "):
                    file = ln[6:]
                elif ln[:1] == "-":
                    for w in _defined(ln[1:]):
                        before.setdefault((w, " ".join(ln[1:].split())), set()).add(file)
                elif ln[:1] == "+" and not ln.startswith("+++ "):
                    after.add(" ".join(ln[1:].split()))
            out: dict[str, set[str]] = {}
            for (w, text), files in before.items():
                if text not in after and w in self._names:  # moved lines did not change
                    out.setdefault(w, set()).update(files)
            self._diffs[base] = out
        return self._diffs[base]


def _defines(line: str, name: str) -> bool:
    """Whether a line of code defines `name`: with a keyword, as a field or variable, as `type name(`, or as an option."""
    if name in _defined(line):
        return True
    text = line.strip()
    before, found, after = text.partition(name)
    if not found:
        return False
    after = after.lstrip()
    if after[:1] in ("=", ":") and after[:2] not in ("==", "::") and before.strip(" \t@&*").replace(" ", "").isidentifier() | (not before.strip(" @")):
        return True
    ws = words(before)
    typed = bool(ws) and before[-1:] in (" ", "*", "&") and "(" not in before and "=" not in before and "." not in before
    return typed and ws[-1] not in ("return", "if", "unless", "while", "and", "or", "not", "puts", "new") and after[:1] in ("(", ";")


def _defined(line: str) -> list[str]:
    """Return the names a line of code defines, in any language that has a keyword for it."""
    ws = words(line)
    out = [b for a, b in zip(ws, ws[1:]) if a in DEFINING and b not in DEFINING and b != "self" and f"{a} {b}" in line]
    return out + [b for a, b in zip(ws, ws[1:]) if a == "self" and f"def self.{b}" in line]


# ---------------------------------------------------------------- Whole folders
def check_folders(roots: Sequence[str], cfg: DocsConfig) -> dict[str, Any]:
    """Check every Markdown file below `roots`, and note outdated names for the answers that use the docs."""
    out: dict[str, Any] = {"docs": [], "unknown": {}}
    checks: dict[Path, SourceCheck] = {}
    for raw in roots:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"docs folder {raw} does not exist")
        top = repository(root)
        check = checks.get(top) or checks.setdefault(top, SourceCheck(top))
        if check.unknown:
            out["unknown"][str(top)] = check.unknown
        for path in _markdown_files(root):
            if path.name.lower().startswith(HISTORY_DOCS):
                continue
            state, (doc, _) = check.check(path), read_doc(path, top)
            entry: dict[str, Any] = {"file": f"{top.name}/{path.relative_to(top).as_posix()}", **asdict(state)}
            if doc is not None:
                known = FactFile.load(cfg.facts_dir, doc.id)
                notes = {o.name: o.note() for o in state.outdated}
                if not state.unknown and notes != known.outdated:
                    known.outdated = notes
                    known.save(cfg.facts_dir, doc)
                if known.facts:
                    cov = coverage(doc, known)
                    entry["coverage"] = {**asdict(cov), "share": round(cov.share, 4)}
            out["docs"].append(entry)
    return out


def write_folders(roots: Sequence[str], llm: Any, cfg: DocsConfig, *, model: Optional[str] = None,
                  say: Callable[[str], None] = print) -> FactsReport:
    """Write the missing facts for every indexed doc below `roots`. Finished docs are kept if a later one fails."""
    docs: dict[str, Doc] = {}
    for raw in roots:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"docs folder {raw} does not exist")
        top = repository(root)
        for path in _markdown_files(root):
            doc, _ = read_doc(path, top)
            if doc is not None:
                docs[doc.id] = doc
    total = FactsReport()
    with ThreadPoolExecutor(8) as ex:
        jobs = [(d, ex.submit(write_facts, d, llm, cfg, model=model)) for d in docs.values()]
        for doc, job in jobs:
            rep = job.result()
            if rep.n_sections:
                say(f"{doc.name}: {rep.n_facts} facts from {rep.n_sections} new or changed sections")
            for k, v in asdict(rep).items():
                setattr(total, k, getattr(total, k) + v)
    return total


def print_report(rep: dict[str, Any], min_coverage: float, say: Callable[[str], None] = print) -> bool:
    """Print what to fix. Returns whether nothing has to be."""
    ok, n_facts = True, 0
    for top, why in rep["unknown"].items():
        say(f"{top}: cannot tell whether the docs are up to date ({why})")
    for d in rep["docs"]:
        lines = [f"outdated, line {o['line']}: `{o['name']}` {Outdated(**o).note()}" for o in d["outdated"]]
        cov = d.get("coverage")
        if cov:
            n_facts += cov["n_facts"]
            if cov["unwritten"]:
                lines.append(f"facts missing or outdated for: {', '.join(cov['unwritten'])} (run `memkernel docs facts`)")
            if cov["share"] < min_coverage:
                lines.append(f"facts cover {cov['share']:.0%}, missing: {', '.join(cov['missing'][:12])}")
        ok = ok and not lines
        for o in d["maybe"]:
            lines.append(f"worth a look, line {o['line']}: `{o['name']}` {Outdated(**o).note()}")
        if d["changed"]:
            lines.append(f"worth a look, definition changed since the doc: {', '.join(d['changed'][:8])}"
                         + (f" and {len(d['changed']) - 8} more" if len(d["changed"]) > 8 else ""))
        if lines:
            say("\n  ".join([d["file"], *lines]))
    with_facts = [d["coverage"] for d in rep["docs"] if d.get("coverage")]
    n_lit = sum(c["n_literals"] for c in with_facts)
    say(f"{len(rep['docs'])} docs checked, {sum(len(d['outdated']) for d in rep['docs'])} outdated names"
        + (f"; {n_facts} facts cover {1 - sum(len(c['missing']) for c in with_facts) / max(1, n_lit):.0%} of {len(with_facts)} docs" if with_facts else ""))
    return ok


def report_json(rep: dict[str, Any]) -> str:
    return json.dumps(rep, ensure_ascii=False, indent=2)
