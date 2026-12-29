"""Command-line interface for MemKernel (`memkernel`)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from . import common as C
from .config import MemKernelConfig, StoreConfig
from .doccheck import check_folders, print_report, report_json, write_folders
from .docs import left_out
from .llm import build_llm_client
from .serve import add_arguments as add_serve_arguments, run as _cmd_serve
from .session import MemKernelSession
from .store import compute_layout
from .webui import main as webui_main


def _cmd_layout(args) -> int:
    print(f"{'Cap KB':>7} | {'Layout B':>9} | {'Tx B':>6} | {'Pages(P)':>8} | {'Idx(I)':>6} | {'Items(M)':>8} | {'Ents(E)':>7} | {'Edges(G)':>8} | {'~Fact Tok':>9}")
    print("-" * 92)
    for kb in args.kb:
        L = compute_layout(capacity_bytes=kb * 1024)
        print(
            f"{kb:>7} | {L.layout_bytes:>9} | {L.tx_bytes:>6} | {L.P:>8} | {L.I:>6} | {L.M:>8} | {L.E:>7} | {L.G:>8} | {L.P * L.page_tokens:>9}"
        )
    return 0


def _cmd_audit(args) -> int:
    rep = C.audit_elegance()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["ok"] else 1


def _warn_failed_writes(sess: MemKernelSession, seen: int) -> int:
    n = sess.write_error_count
    if n > seen:
        print(f"Warning: storing memories failed {n - seen} times: {sess.last_write_error}", file=sys.stderr)
    return n


def _save_snapshot(sess: MemKernelSession, path: str) -> bool:
    try:
        sess.save(path)
    except Exception as e:
        if str(e) != sess.last_write_error:  # the file itself could not be written
            print(f"Not saved to {path}: {e}", file=sys.stderr)
        else:
            print(f"Saved snapshot to {path}, but without the turns that could not be stored: {e}", file=sys.stderr)
        return False
    print(f"Saved snapshot to {path}")
    return True


def _cmd_chat(args) -> int:
    cfg = MemKernelConfig.from_file(args.config) if args.config else MemKernelConfig.from_preset(
        args.capacity_kb, provider=args.provider
    )
    cfg.apply_env_overrides()
    if args.model:
        cfg.llm.model = args.model
        cfg.session.model = args.model
    if args.window_k is not None:
        cfg.session.window_k = args.window_k
    if args.docs:
        cfg.docs.roots = args.docs
    if args.doc_facts:
        cfg.docs.facts = True

    sess = MemKernelSession.from_config(cfg, lazy_retrieval=(cfg.retrieval.backend != "llama_cpp"))
    if args.load:
        sess.load(args.load)
    print(
        f"MemKernel REPL (capacity={cfg.store.capacity_kb} KB, model={cfg.llm.model}, "
        f"window_k={cfg.session.window_k}). Commands: /sleep /state /brief <task> /save <path> /quit"
    )
    if sess.docs is not None and sess.docs.skipped:
        print(left_out(sess.docs.skipped), file=sys.stderr)
    warned = 0
    saved = True
    try:
        while True:
            warned = _warn_failed_writes(sess, warned)
            try:
                line = input("\nYou> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            try:
                if line == "/sleep":
                    print(json.dumps(sess.end_day(), ensure_ascii=False, indent=2))
                elif line == "/state":
                    st = sess.inspect_state()
                    keys = ("day", "turns", "write_error_count", "last_write_error", "usage")
                    print(json.dumps({k: st.get(k) for k in keys}, ensure_ascii=False, indent=2))
                elif line.startswith("/brief "):
                    print(sess.build_subagent_brief(line[7:].strip()).as_prompt())
                elif line.startswith("/save "):
                    _save_snapshot(sess, line[6:].strip())
                else:
                    res = sess.chat(line)
                    print(f"\nAssistant ({res.prompt_tokens} ptok, {res.latency_ms:.0f}ms, recalled={len(res.recalled)})>\n{res.reply}")
            except Exception as e:  # keep the conversation when one request fails
                print(f"Error: {e}", file=sys.stderr)
    finally:
        if args.save:
            saved = _save_snapshot(sess, args.save)
        if sess.write_error_count:
            print(
                f"{sess.write_error_count} memory writes failed in this session, the last one with: {sess.last_write_error}",
                file=sys.stderr,
            )
        sess.close()
    return 0 if saved else 1


def _cmd_docs(args) -> int:
    cfg = MemKernelConfig.from_file(args.config) if args.config else MemKernelConfig()
    if args.docs_cmd == "check":
        rep = check_folders(args.dirs, cfg.docs)
        if args.json:
            print(report_json(rep))
        return 0 if print_report(rep, args.min_coverage / 100, (lambda _: None) if args.json else print) else 1
    cfg.apply_env_overrides()
    if args.model:
        cfg.llm.model = args.model
    rep = write_folders(args.dirs, build_llm_client(cfg.llm), cfg.docs, model=cfg.llm.model)
    print(f"{rep.n_facts} new facts from {rep.n_sections} sections, {rep.prompt_tokens} prompt and "
          f"{rep.completion_tokens} completion tokens" + (f", {len(rep.dropped)} dropped for naming unknown code" if rep.dropped else ""))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="memkernel", description="MemKernel CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lay = sub.add_parser("layout", help="Inspect exact 5-zone physical byte layout for any capacity (KB)")
    p_lay.add_argument("--kb", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    p_lay.set_defaults(func=_cmd_layout)

    p_aud = sub.add_parser("audit", help="Check the package's code limits: regex count, core file size, hint symbols (not a security review)")
    p_aud.set_defaults(func=_cmd_audit)

    p_chat = sub.add_parser("chat", help="Start interactive terminal chat session")
    p_chat.add_argument("--config", default=None)
    p_chat.add_argument("--provider", default="openai_compatible")
    p_chat.add_argument("--capacity-kb", type=int, default=128)
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--window-k", type=int, default=None)
    p_chat.add_argument("--load", default=None, help="Load .npz memory snapshot")
    p_chat.add_argument("--save", default=None, help="Save .npz memory snapshot on exit")
    p_chat.add_argument("--docs", nargs="+", metavar="DIR", default=None, help="Answer from the Markdown docs in these folders too")
    p_chat.add_argument("--doc-facts", action="store_true", help="Prefer the facts of `memkernel docs facts` over loading sections")
    p_chat.set_defaults(func=_cmd_chat)

    p_ui = sub.add_parser("ui", help="Launch Glass-Box WebUI")
    p_ui.add_argument("--config", default=None)
    p_ui.add_argument("--provider", default=None)
    p_ui.add_argument("--capacity-kb", type=int, default=None)
    p_ui.add_argument("--model", default=None)
    p_ui.add_argument("--host", default="127.0.0.1", help="Address to listen on. Other computers can reach any but the default, so it then needs the token in the printed address")
    p_ui.add_argument("--port", type=int, default=8847)
    p_ui.add_argument("--docs", nargs="+", metavar="DIR", default=None, help="Answer from the Markdown docs in these folders too")

    p_ui.add_argument("--doc-facts", action="store_true", help="Prefer the facts of `memkernel docs facts` over loading sections")

    p_srv = sub.add_parser("serve", help="Run the local HTTP memory service (one store per project)")
    add_serve_arguments(p_srv)
    p_srv.set_defaults(func=_cmd_serve)

    p_docs = sub.add_parser("docs", help="Check Markdown docs against the code, or write facts from them")
    docs_sub = p_docs.add_subparsers(dest="docs_cmd", required=True)
    p_check = docs_sub.add_parser("check", help="Find outdated names in docs and gaps in their facts (no LLM; exit 1 if any)")
    p_check.add_argument("dirs", nargs="+", metavar="DIR")
    p_check.add_argument("--config", default=None)
    p_check.add_argument("--min-coverage", type=float, default=90, metavar="PERCENT", help="Lowest share of a doc's names its facts must mention")
    p_check.add_argument("--json", action="store_true")
    p_facts = docs_sub.add_parser("facts", help="Have the LLM write facts for new and changed sections (sends the docs to it)")
    p_facts.add_argument("dirs", nargs="+", metavar="DIR")
    p_facts.add_argument("--config", default=None)
    p_facts.add_argument("--model", default=None)
    p_docs.set_defaults(func=_cmd_docs)

    args, rest = ap.parse_known_args(argv)
    if rest and args.cmd in ("serve", "docs"):
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.cmd == "ui":
        ui_args = []
        if args.config:
            ui_args += ["--config", args.config]
        if args.provider:
            ui_args += ["--provider", args.provider]
        if args.capacity_kb is not None:
            ui_args += ["--capacity-kb", str(args.capacity_kb)]
        if args.model:
            ui_args += ["--model", args.model]
        if args.docs:
            ui_args += ["--docs", *args.docs]
        if args.doc_facts:
            ui_args += ["--doc-facts"]
        ui_args += ["--host", args.host, "--port", str(args.port)] + rest
        webui_main(ui_args)
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
