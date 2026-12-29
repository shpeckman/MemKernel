"""Facts from Markdown docs, and two checks that need no LLM.

- `write_facts` has an LLM turn each new or changed section into facts, then asks again for what they left out.
- `coverage` tells which names, code and numbers of a doc its facts do not mention.
- `SourceCheck` tells which names a doc uses that the code no longer has, from the git history.
"""
from __future__ import annotations

import difflib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from . import common as C
from .config import DocsConfig
from .docs import Doc, DocsFolder, FactFile, GitError, Repository, left_out, mark_code, mentions, read_doc, words

FACTS_SYS = """Turn a section of documentation into facts for a search index. Write one fact per line and nothing else.
- Cover everything a reader could ask about: every type, method, option, default, limit, key, event, error and rule.
- Each fact stands alone: name the library and the subject, never "it" or "this section". At most 45 words.
- Copy names, signatures, numbers and code exactly, code in backticks. When there is a code example, include the essential call.
- Add nothing the section does not say."""
GAP_ROUNDS = 2
NOT_SOURCE = (".md", ".markdown", ".rst", ".adoc", ".txt", ".html", ".lock", ".svg", ".cast")
HISTORY_DOCS = ("changelog", "license", "history", "news", "releases")
HISTORY_FORMATS = ("", ".json", ".log", ".old", ".toml", ".xml", ".yaml", ".yml")  # with another ending, such a name stands for code
DEFINING = frozenset(
    "def fun func function fn class struct module enum record macro alias annotation lib type interface trait "
    "property getter setter union namespace typedef".split()
)
DATA = (".yml", ".yaml", ".json", ".toml", ".sh", ".fish", ".ps1", ".bat", ".cfg", ".ini")  # their keys are no API
MAX_UNTRACKED_BYTES = 2_000_000  # a larger file that git does not track is no source code
GIT_SECONDS = 600.0  # for one git call: a search through a long history takes minutes
SOURCE_PATHS = ("--", ".", *(f":(exclude,icase,glob)**/*{s}" for s in NOT_SOURCE))  # `_is_source` decides on the rest


# ---------------------------------------------------------------- What a text names
def _split_code(text: str) -> tuple[list[str], list[str], list[str]]:
    """Split Markdown into (inline code, prose lines, lines of code blocks)."""
    inline: list[str] = []
    prose: list[str] = []
    block: list[str] = []
    for ln, kind in mark_code(text):
        if kind == "code":
            block.append(ln)
        elif kind == "prose":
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
    for key, (heading, text) in doc.fact_sections().items():
        got = known.facts.get(key)
        if got is None:
            out.unwritten.append(heading or "(introduction)")
        else:
            facts += got
            texts.append(text)
    names = dict.fromkeys(s for t in texts for s in literals(t))
    have = "\n".join(facts)
    out.n_facts = len(facts)
    out.n_literals = len(names)
    out.missing = [s for s in names if not mentions(have, s)]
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
    """Write facts for the sections of `doc` that have none yet, and forget those of text that is gone.

    What is finished is kept if this fails. A section whose reply was cut off does not stop the others. One that got
    no facts is asked again next time, unless all it names is in the facts of other sections.
    """
    rep, known, stored = FactsReport(), FactFile.of(cfg.facts_dir, doc), FactFile.load(cfg.facts_dir, doc.id)
    keys = doc.fact_sections()
    known.facts = {k: f for k, f in known.facts.items() if k in keys}
    new = [k for k in keys if k not in known.facts or (k in known.unfinished and not known.facts[k])]
    todo = [k for k in keys if k in new or k in known.unfinished]
    known.unfinished = [k for k in todo if k in known.facts]
    cut_off: dict[str, str] = {}  # key -> heading, of sections whose last reply was cut off
    rep.n_sections = len(todo)
    allowed = {w.lower() for w in words("\n".join([doc.name, doc.title, doc.description, *(t for _, t in doc.sections)]))}

    def missing_names() -> dict[str, list[str]]:
        """Return the names that no fact of the doc mentions, for each unfinished section that has some."""
        all_facts = [f for fs in known.facts.values() for f in fs]
        return {k: names for k in known.unfinished if (names := _lacking(keys[k][1], all_facts))}

    def ask(key: str, more: str = "") -> Optional[list[str]]:
        """Return the facts of the reply, or None if it was cut off."""
        heading, text = keys[key]
        r = llm.chat(
            [{"role": "system", "content": FACTS_SYS},
             {"role": "user", "content": f'File {doc.name}, document "{doc.title}", section "{heading or "introduction"}":\n\n{text}{more}'}],
            model=model, max_tokens=4000, temperature=0.0, tag="doc_facts",
        )
        rep.prompt_tokens += r.prompt_tokens
        rep.completion_tokens += r.completion_tokens
        if r.finish_reason == "length":
            cut_off[key] = heading or "(introduction)"
            return None
        cut_off.pop(key, None)
        facts = []
        for ln in r.content.splitlines():
            fact = C.clean_text(ln.strip().removeprefix("- "))
            if len(fact) <= 10 or fact.startswith("```"):
                continue
            made_up = [w for code in _split_code(fact)[0] for w in words(code) if w.lower() not in allowed]
            (rep.dropped if made_up else facts).append(fact)
        return facts

    try:
        for key in new:
            if (got := ask(key)) is not None:
                known.facts[key] = got
                known.unfinished = [k for k in todo if k in known.unfinished or k == key]
        for _ in range(GAP_ROUNDS):
            for key, missing in missing_names().items():
                got = known.facts[key]
                got += [f for f in ask(key, (
                    "\n\n---\nFacts already written:\n" + "\n".join(got) + "\n\n---\nThese are not covered yet: "
                    + ", ".join(f"`{m}`" for m in missing)
                    + "\nWrite only the additional facts needed to cover them, several per fact where they belong together. "
                    "Skip names that are only made up for an example. Write NONE if nothing is left."
                )) or () if f not in got]
        known.unfinished = [k for k in missing_names() if k in cut_off or not known.facts[k]]
    finally:
        rep.n_facts = sum(len(known.facts.get(k, ())) for k in todo)
        if known != stored:
            known.save(cfg.facts_dir, doc)
    if cut_off:
        raise RuntimeError(f"{doc.name}: the facts of these sections were cut off; split them: {', '.join(dict.fromkeys(cut_off.values()))}")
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


def _is_source(path: str) -> bool:
    """Whether the file at `path` holds code, so neither a doc nor a record of what the code once had."""
    name = Path(path.lower())
    return not name.name.endswith(NOT_SOURCE) and not (name.name.startswith(HISTORY_DOCS) and name.suffix in HISTORY_FORMATS)


def _changes(diff: Iterable[str], wanted: Callable[[str], bool] = _is_source) -> Iterator[tuple[str, str, str]]:
    """Yield (file, "+" or "-", text) for each changed line in the lines of a diff, of the files that are `wanted`."""
    path, head, take = "", False, False
    for ln in diff:
        if ln.startswith("diff --git "):
            path, head = "", True
        elif ln.startswith("@@"):
            if head:
                head, take = False, wanted(path)
        elif head:
            if ln[:4] in ("--- ", "+++ ") and ln[4:] != "/dev/null":
                path = ln[4:].strip('"\t')[2:]
        elif take and ln[:1] in ("+", "-"):
            yield path, ln[0], ln[1:]


def _commits(log: Iterable[str]) -> Iterator[tuple[str, list[str]]]:
    """Yield each commit of a log whose commits start with a NUL character, with the lines of its diff."""
    commit, diff = "", []
    for ln in log:
        if ln[:1] == "\0":
            if commit:
                yield commit, diff
            commit, diff = ln[1:], []
        else:
            diff.append(ln)
    if commit:
        yield commit, diff


@dataclass
class _Removal:
    """How a name left the code."""

    commit: str  # "" for changes that are not committed yet
    now: str  # a similar name that came at the same time, or ""
    defined: bool  # whether the code defined the name, not only used it


class SourceCheck:
    """Compares docs with the code of one git repository, as it is on disk."""

    def __init__(self, top: Path):
        self.top = top
        self._names: set[str] = set()
        self._removed: dict[str, Optional[_Removal]] = {}  # None: the code never had it, or still has it
        self._diffs: dict[str, dict[str, set[str]]] = {}
        self._gone_docs: Optional[dict[str, list[str]]] = None
        self._told: dict[tuple[str, ...], str] = {}  # what git said about commits
        self._failed = ""  # why the search for removed names did not end
        try:
            self.unknown = self._open()
        except GitError as e:
            self.unknown = str(e)

    def _open(self) -> str:
        """Read all names in the code. Returns why docs cannot be checked, or ""."""
        repo = Repository.around(self.top, GIT_SECONDS)
        head = repo.head() if repo else ""
        if repo is None or not head:
            return "not a git repository with commits"
        if repo.shallow:
            return "shallow clone, the history is missing"
        if repo.partial:
            return "partial clone, the history has no file contents"
        if any(e.startswith("S ") and not (self.top / e[2:]).exists() for e in repo.git("ls-files", "-ctz").split("\0")):
            return "sparse checkout, some files are not on disk"
        self._repo, self._head = repo, head
        self._docs = {p for p in repo.git("ls-tree", "-rz", "--name-only", head).split("\0") if p.lower().endswith(".md")}
        self._edited = set(repo.git("diff", "--ignore-submodules=all", "--name-only", "--no-renames", "-z", head, "--", "*.md").split("\0"))
        for limit, kind in ((None, ("-c",)), (MAX_UNTRACKED_BYTES, ("-o", "--exclude-standard"))):
            for name in repo.git("ls-files", "-z", *kind).split("\0"):
                if name and _is_source(name):
                    self._names.update(words(name))
                    self._names.update(self._read_names(self.top / name, limit))
        return ""

    @staticmethod
    def _read_names(path: Path, limit: Optional[int]) -> list[str]:
        try:
            if not path.is_file() or (limit is not None and path.stat().st_size > limit):
                return []
            raw = path.read_bytes()
        except OSError:
            return []
        return words(raw.decode("utf-8", "replace")) if b"\0" not in raw[:8000] else []  # as git tells binary files

    def check(self, path: Path) -> DocState:
        """Return what in the doc at `path` no longer fits the code."""
        if self.unknown:
            return DocState(unknown=self.unknown)
        try:
            return self._check(path)
        except GitError as e:
            return DocState(unknown=str(e))
        except OSError as e:
            return DocState(unknown=f"cannot read the doc: {e.strerror or e}")

    def _check(self, path: Path) -> DocState:
        state, where = DocState(), self._used_names(_read_text(path))
        self.search([path])
        gone = [n for n in where if n not in self._names]
        if any(n not in self._removed for n in gone):
            state.unknown = self._failed
        removed = {n: r for n in gone if (r := self._removed.get(n))}
        rel = path.relative_to(self.top).as_posix()
        written = self._written(self._committed_path(rel), set(removed)) if removed else {}
        for n, r in removed.items():
            if why := self._why(r, written.get(n, "")):
                (state.outdated if r.defined else state.maybe).append(Outdated(n, where[n], why, r.now))
        if rel in self._docs and rel not in self._edited:
            changed = self._changed_definitions(self._log("-1", self._head, "--", f":(literal){rel}"))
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

    def _log(self, *args: str) -> str:
        """Return the hash of the newest commit that fits, or ""."""
        return self._repo.git("log", "--format=%H", *args).strip()

    def _tell(self, *args: str, no: Sequence[int] = ()) -> str:
        """Return what git says about commits. It never changes, so it is asked once."""
        if args not in self._told:
            self._told[args] = self._repo.git(*args, no=no).strip()
        return self._told[args]

    def _why(self, removal: _Removal, written: str) -> str:
        """Return how a name left the code, or "" if the doc took it up only after that, in the commit `written`."""
        if not written:
            return ""  # new in the doc, so written about code that was already gone
        if not removal.commit:
            return "is removed by uncommitted changes"
        if written == removal.commit or self._tell("merge-base", written, removal.commit, no=(1,)) != written:
            return ""  # on purpose, or about another thing
        return "was removed in " + self._tell("show", "-s", "--format=%h (%as, %s)", removal.commit)

    def _written(self, rel: str, names: set[str]) -> dict[str, str]:
        """Return the last commit that changed how often the doc at `rel`, or where it was before, has each name."""
        out: dict[str, str] = {}
        log = self._repo.lines("log", "--format=%x00%H", "-p", "-U0", "--follow", self._head, "--", f":(literal){rel}")
        for commit, diff in _commits(log):
            more: Counter[str] = Counter()
            for _, sign, text in _changes(diff, lambda _: True):
                for n in names.intersection(ws := words(text)):
                    more[n] += ws.count(n) if sign == "+" else -ws.count(n)
            found = {n for n, k in more.items() if k}
            out.update(dict.fromkeys(found, commit))
            names = names - found
            if not names:
                break
        return out

    def _committed_path(self, rel: str) -> str:
        """Return the path of a doc in the last commit. It differs from `rel` if the doc was moved since."""
        if rel in self._docs:
            return rel
        if self._gone_docs is None:
            self._gone_docs = {p: self._repo.git("cat-file", "blob", f"{self._head}:{p}").splitlines()
                               for p in sorted(self._docs) if not (self.top / p).is_file()}
        found, share = rel, 0.5
        alike = difflib.SequenceMatcher(None, [], _read_text(self.top / rel).splitlines(), False)
        for p, old in self._gone_docs.items():
            alike.set_seq1(old)
            if alike.real_quick_ratio() > share and alike.quick_ratio() > share and alike.ratio() > share:
                found, share = p, alike.ratio()
        return found

    def search(self, docs: Iterable[Path]) -> None:
        """Look up how the names that `docs` use left the code. For many docs at once it takes as long as for one."""
        used: set[str] = set()
        for path in docs:
            try:
                used.update(self._used_names(_read_text(path)))
            except OSError:
                continue  # `check` tells
        names = used - self._names - self._removed.keys()
        if self.unknown or self._failed or not names:
            return
        try:
            self._search_history(names)
        except GitError as e:
            self._failed = str(e)

    def _search_history(self, names: set[str]) -> None:
        """Find the last change that left less of each name in the code. Names it never had stay without a removal."""
        uncommitted = self._repo.diff(self._head, *SOURCE_PATHS).split("\n")
        log = self._repo.lines("log", "--format=%x00%H", "-p", "-U0", "--no-renames", self._head, *SOURCE_PATHS)
        for commit, diff in chain([("", uncommitted)], _commits(log)):
            if names.isdisjoint(words("\n".join(diff))):
                continue
            changes, left = list(_changes(diff)), Counter()
            for _, sign, text in changes:
                for w in names.intersection(ws := words(text)):
                    left[w] += ws.count(w) if sign == "+" else -ws.count(w)
            gone = {n for n, more in left.items() if more < 0}
            self._removed.update(self._describe(commit, gone, changes))
            names = names - gone
            if not names:
                return
        self._removed.update(dict.fromkeys(names))

    def _describe(self, commit: str, names: Iterable[str], diff: list[tuple[str, str, str]]) -> dict[str, _Removal]:
        """Return the removal of each name by the change `diff`."""
        added = sorted({w for _, sign, text in diff if sign == "+" for w in _defined(text)} & self._names)
        return {n: _Removal(commit, next(iter(difflib.get_close_matches(n, added, 1, 0.6)), ""), any(
            sign == "-" and n in text and not path.endswith(DATA) and _defines(text, n) for path, sign, text in diff)) for n in names}

    def _changed_definitions(self, base: str) -> dict[str, set[str]]:
        """Return the names whose defining line differs from `base`, with the files."""
        if base not in self._diffs:
            before: dict[tuple[str, str], set[str]] = {}
            after: set[str] = set()
            for path, sign, text in _changes(self._repo.diff(base, *SOURCE_PATHS).split("\n")):
                line = " ".join(text.split())
                if sign == "+":
                    after.add(line)
                else:
                    for w in _defined(text):
                        before.setdefault((w, line), set()).add(path)
            out: dict[str, set[str]] = {}
            for (w, line), files in before.items():
                if line not in after and w in self._names:  # moved lines did not change
                    out.setdefault(w, set()).update(files)
            self._diffs[base] = out
        return self._diffs[base]


def _read_text(doc: Path) -> str:
    return doc.read_text(encoding="utf-8", errors="replace")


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
        try:
            folder = DocsFolder(raw, GIT_SECONDS)
            paths = [p for p in folder.files() if not p.name.lower().startswith(HISTORY_DOCS)]
        except GitError as e:
            out["unknown"][str(raw)] = str(e)
            continue
        top = folder.top
        check = checks.get(top) or checks.setdefault(top, SourceCheck(top))
        if check.unknown:
            out["unknown"][str(top)] = check.unknown
        check.search(paths)
        for path in paths:
            state, (doc, _) = check.check(path), read_doc(path, top)
            if state.unknown and not check.unknown:
                out["unknown"][str(path)] = state.unknown
            entry: dict[str, Any] = {"file": f"{top.name}/{path.relative_to(top).as_posix()}", **asdict(state)}
            if doc is not None:
                known = FactFile.of(cfg.facts_dir, doc)
                notes = {o.name: o.note() for o in state.outdated}
                if not state.unknown and (notes != known.outdated or known.lacks_earlier_notes(cfg.facts_dir, doc)):
                    known.outdated, known.checked = notes, True
                    known.save(cfg.facts_dir, doc)
                if known.facts:
                    cov = coverage(doc, known)
                    entry["coverage"] = {**asdict(cov), "share": round(cov.share, 4)}
            out["docs"].append(entry)
    return out


def write_folders(roots: Sequence[str], llm: Any, cfg: DocsConfig, *, model: Optional[str] = None,
                  say: Callable[[str], None] = print) -> FactsReport:
    """Write the missing facts for every indexed doc below `roots`. Finished sections are kept if another one fails."""
    docs: dict[str, Doc] = {}
    skipped: list[str] = []
    for raw in roots:
        folder = DocsFolder(raw, GIT_SECONDS)
        for path in folder.files():
            doc, why = read_doc(path, folder.top)
            if doc is not None:
                docs[doc.id] = doc
            else:
                skipped.append(why)
    if skipped:
        say(left_out(skipped))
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
