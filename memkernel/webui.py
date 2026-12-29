"""MemKernel Glass-Box WebUI (default port 8847).

Interactive inspection & live configuration:
- Chat & Software Engineering modes + untrusted [T] tool/subagent output box (live U > T > A demo)
- Live configuration controls: physical capacity (KB), window_k, max_recalled_items, persona, model, auto-sleep
- Side-by-side comparison: MemKernel vs same-backbone NoMem (reply + prompt tokens + latency)
- Real-time glass-box panels: 5-zone physical byte map, 3-section <profile>, active items,
  0-decode Reranker score trace, and static AST elegance badge.
"""
from __future__ import annotations

import argparse
import copy
import hmac
import ipaddress
import secrets
import socket
import threading
from dataclasses import replace
from http.server import ThreadingHTTPServer
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlsplit

from . import common as C
from .config import MemKernelConfig, SessionConfig, StoreConfig
from .docs import DocIndex
from .embed import build_retrieval_stack
from .llm import build_llm_client
from .localhttp import LocalHandler, ServiceError
from .session import MemKernelSession

CODING_CALLER_SYS = (
    "Mode: Software Engineering Partner. Give crisp, directly runnable code/commands, "
    "strictly obey all user repository constraints and architecture rules, and cite exact file:line or error codes from logs."
)
# What `/api/options` can change: the parameters of `WebUIApp.set_options`.
OPTIONS = (
    "model", "mode", "persona_prompt", "capacity_kb", "window_k", "max_recalled_items", "profile_max_user",
    "auto_sleep_enabled", "auto_sleep_min_turns", "auto_sleep_pressure",
)


class WebUIApp:
    """Thread-safe Glass-Box WebUI controller hosting both MemKernel and parallel NoMem sessions."""

    def __init__(self, config: Optional[MemKernelConfig] = None, *, lazy_retrieval: bool = False):
        self.config = copy.deepcopy(config or MemKernelConfig.from_preset(128, provider="mock"))
        self.mode = "chat"
        self.lock = threading.RLock()
        self.gpu_lock = threading.RLock()

        self.llm = build_llm_client(self.config.llm, mock_handler=self._mock_handler)
        self.tok, self.emb, self.rr = build_retrieval_stack(
            self.config.retrieval, gpu_lock=self.gpu_lock, lazy=lazy_retrieval
        )
        # Built once: Reset and capacity changes keep the docs.
        self.docs = DocIndex(self.tok, self.emb, self.rr, self.config.docs, self.config.store) if self.config.docs.roots else None
        self.elegance = C.audit_elegance()
        self.history: list[dict[str, Any]] = []
        self.last_trace: dict[str, Any] = {}
        self.last_sleep: dict[str, Any] = {}
        self._init_sessions()

    @staticmethod
    def _mock_handler(messages: list[dict], kwargs: dict):
        sname = kwargs.get("schema_name", "")
        if sname in ("memkernel_memory_ops", "memkernel_sleep_ops", "memkernel_tool_ops"):
            return {"ops": []}
        return f"[mock reply] received: {str(messages[-1].get('content', ''))[-80:]}"

    def _init_sessions(self) -> None:
        caller_sys = CODING_CALLER_SYS if self.mode == "coding" else self.config.session.caller_system
        scfg = copy.deepcopy(self.config.session)
        scfg.arm = "memkernel"
        scfg.model = self.config.llm.model
        scfg.caller_system = caller_sys

        self.mk_sess = MemKernelSession(
            self.llm, self.tok, self.emb, self.rr,
            session_cfg=scfg,
            store_cfg=copy.deepcopy(self.config.store),
            ops_cfg=copy.deepcopy(self.config.ops),
            session_id="memkernel-webui",
            docs=self.docs,
        )
        nomem_cfg = SessionConfig(
            arm="nomem",
            model=self.config.llm.model,
            persona_prompt=scfg.persona_prompt,
            persona_prompt_file=scfg.persona_prompt_file,
            caller_system=caller_sys,
            window_k=scfg.window_k,
            reply_max_tokens=scfg.reply_max_tokens,
            reply_temperature=scfg.reply_temperature,
            reply_reasoning_effort=scfg.reply_reasoning_effort,
        )
        self.nomem_sess = MemKernelSession(
            self.llm, self.tok, self.emb, self.rr,
            session_cfg=nomem_cfg,
            session_id="memkernel-webui-nomem",
        )

    def set_options(
        self,
        *,
        model: Optional[str] = None,
        mode: Optional[str] = None,
        persona_prompt: Optional[str] = None,
        capacity_kb: Optional[int] = None,
        window_k: Optional[int] = None,
        max_recalled_items: Optional[int] = None,
        profile_max_user: Optional[int] = None,
        auto_sleep_enabled: Optional[bool] = None,
        auto_sleep_min_turns: Optional[int] = None,
        auto_sleep_pressure: Optional[float] = None,
    ) -> dict[str, Any]:
        with self.lock:
            rebuild_store = False
            if model and model.strip():
                m = model.strip()
                self.config.llm.model = m
                self.config.session.model = m
                self.mk_sess.cfg.model = m
                self.nomem_sess.cfg.model = m
                if self.mk_sess.updater:
                    self.mk_sess.updater.cfg.model = m
                if self.mk_sess.sleeper:
                    self.mk_sess.sleeper.cfg.model = m
            if mode in ("chat", "coding"):
                self.mode = mode
                cs = CODING_CALLER_SYS if mode == "coding" else ""
                self.mk_sess.cfg.caller_system = cs
                self.nomem_sess.cfg.caller_system = cs
            if persona_prompt is not None and persona_prompt.strip():
                pp = persona_prompt.strip()
                self.config.session.persona_prompt = pp
                self.config.session.persona_prompt_file = None
                self.mk_sess.cfg.persona_prompt = pp
                self.mk_sess.cfg.persona_prompt_file = None
                self.nomem_sess.cfg.persona_prompt = pp
                self.nomem_sess.cfg.persona_prompt_file = None
            if window_k is not None:
                wk = max(0, min(32, int(window_k)))
                self.config.session.window_k = wk
                self.mk_sess.cfg.window_k = wk
                self.nomem_sess.cfg.window_k = wk
            if max_recalled_items is not None:
                mr = max(1, min(int(self.config.store.k_cand), int(max_recalled_items)))
                self.config.session.max_recalled_items = mr
                self.mk_sess.cfg.max_recalled_items = mr
            if profile_max_user is not None:
                pu = max(0, min(128, int(profile_max_user)))
                self.config.session.profile_max_user = pu
                self.mk_sess.cfg.profile_max_user = pu
            if auto_sleep_enabled is not None:
                self.config.session.auto_sleep_enabled = bool(auto_sleep_enabled)
                self.mk_sess.cfg.auto_sleep_enabled = bool(auto_sleep_enabled)
            if auto_sleep_min_turns is not None:
                mt = max(1, int(auto_sleep_min_turns))
                self.config.session.auto_sleep_min_turns = mt
                self.mk_sess.cfg.auto_sleep_min_turns = mt
            if auto_sleep_pressure is not None:
                ap = max(0.1, min(0.99, float(auto_sleep_pressure)))
                self.config.session.auto_sleep_pressure = ap
                self.mk_sess.cfg.auto_sleep_pressure = ap
            if capacity_kb is not None:
                kb = int(capacity_kb)
                if kb != self.config.store.capacity_kb:
                    self.config.store = replace(
                        self.config.store,
                        capacity_kb=kb,
                        capacity_bytes=None,
                        tx_bytes=None,
                    )
                    rebuild_store = True
            if rebuild_store:
                self.history.clear()
                self.last_trace = {}
                self.last_sleep = {}
                self._init_sessions()
            return self.get_state()

    def chat(self, user: str, *, tool: str = "", compare_nomem: bool = False) -> dict[str, Any]:
        user = (user or "").strip()
        if not user:
            raise ValueError("empty user message")
        with self.lock:
            r_mk = self.mk_sess.chat(user, tool=tool, model=self.config.llm.model, tag="webui_mk")
            self.last_trace = r_mk.trace
            if r_mk.auto_sleep_report:
                self.last_sleep = r_mk.auto_sleep_report
            nomem_out = None
            if compare_nomem:
                r_no = self.nomem_sess.chat(user, tool=tool, model=self.config.llm.model, tag="webui_nomem")
                nomem_out = {
                    "reply": r_no.reply,
                    "prompt_tokens": r_no.prompt_tokens,
                    "completion_tokens": r_no.completion_tokens,
                    "latency_ms": round(r_no.latency_ms, 1),
                }
            else:
                self.nomem_sess.ingest_turn(user, assistant=r_mk.reply, tool=tool)

            entry = {
                "ts": C.now(),
                "day": self.mk_sess.cur_day,
                "user": user,
                "tool": tool,
                "reply": r_mk.reply,
                "model": r_mk.model,
                "recalled": r_mk.recalled,
                "docs": r_mk.trace.get("docs"),
                "prompt_tokens": r_mk.prompt_tokens,
                "completion_tokens": r_mk.completion_tokens,
                "cached_tokens": r_mk.cached_tokens,
                "latency_ms": round(r_mk.latency_ms, 1),
                "billing_source": r_mk.billing_source,
                "cost": r_mk.cost,
                "nomem": nomem_out,
            }
            self.history.append(entry)
            return {"turn": entry, "state": self.get_state()}

    def sleep_new_day(self) -> dict[str, Any]:
        with self.lock:
            self.nomem_sess.end_day()  # first: storing the turns below can fail, but the day still ends
            rep = self.mk_sess.end_day()
            self.last_sleep = rep
            return {"sleep": rep, "state": self.get_state()}

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.history.clear()
            self.last_trace = {}
            self.last_sleep = {}
            self._init_sessions()
            return self.get_state()

    def get_usage(self) -> dict[str, Any]:
        try:
            return self.llm.get_usage()
        except Exception as e:
            return {"error": str(e)}

    def get_state(self) -> dict[str, Any]:
        with self.lock:
            return {
                "provider": self.config.llm.provider,
                "model": self.config.llm.model,
                "mode": self.mode,
                "persona_prompt": self.mk_sess._resolve_persona_prompt(),
                "capacity_kb": self.config.store.capacity_kb,
                "window_k": self.mk_sess.cfg.window_k,
                "max_recalled_items": self.mk_sess.cfg.max_recalled_items,
                "profile_max_user": self.mk_sess.cfg.profile_max_user,
                "auto_sleep_enabled": self.mk_sess.cfg.auto_sleep_enabled,
                "auto_sleep_min_turns": self.mk_sess.cfg.auto_sleep_min_turns,
                "auto_sleep_pressure": self.mk_sess.cfg.auto_sleep_pressure,
                "session": self.mk_sess.inspect_state(),
                "docs": self.docs.summary() if self.docs is not None else None,
                "last_trace": self.last_trace,
                "last_sleep": self.last_sleep,
                "history": self.history[-30:],
                "llm_stats": self.llm.stats(),
                "elegance": {
                    "ok": self.elegance["ok"],
                    "re_calls": self.elegance["total_re_calls"],
                    "max_re_calls": self.elegance["max_re_calls"],
                    "core_lines": self.elegance["core_3file_lines"],
                },
            }

    def close(self) -> None:
        self.mk_sess.close()
        self.nomem_sess.close()
        if hasattr(self.emb, "close"):
            self.emb.close()
        if self.rr is not None and hasattr(self.rr, "close"):
            self.rr.close()


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MemKernel Glass-Box WebUI</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --card:#273449; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); display:flex; height:100vh; overflow:hidden; }
  .left { flex:1.35; display:flex; flex-direction:column; border-right:1px solid #334155; min-width:440px; }
  .right { flex:1; overflow-y:auto; padding:14px; background:#0b1220; min-width:360px; }
  .topbar { padding:10px 14px; background:var(--panel); border-bottom:1px solid #334155; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  .badge { font-size:12px; padding:3px 8px; border-radius:999px; background:#0ea5e922; color:var(--accent); border:1px solid #0ea5e955; }
  .badge.ok { background:#22c55e22; color:var(--ok); border-color:#22c55e55; }
  select, button, input { background:var(--card); color:var(--text); border:1px solid #475569; border-radius:6px; padding:5px 8px; font-size:12px; }
  select, button { cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.primary { background:#0284c7; border-color:#0ea5e9; color:#fff; font-weight:600; }
  .errbar { padding:8px 14px; background:#7f1d1d; color:#fecaca; border-bottom:1px solid var(--bad); font-size:12px; white-space:pre-wrap; }
  .chatlog { flex:1; overflow-y:auto; padding:14px; display:flex; flex-direction:column; gap:12px; }
  .turn { background:var(--panel); border:1px solid #334155; border-radius:10px; padding:12px; }
  .meta { font-size:11px; color:var(--muted); margin-bottom:6px; display:flex; gap:10px; flex-wrap:wrap; }
  .u-msg { color:#bae6fd; white-space:pre-wrap; margin-bottom:6px; }
  .t-msg { background:#111827; border-left:3px solid var(--warn); padding:6px 8px; font-family:monospace; font-size:12px; white-space:pre-wrap; margin-bottom:6px; color:#fcd34d; }
  .a-msg { white-space:pre-wrap; line-height:1.5; }
  .nomem-box { margin-top:8px; padding:8px; background:#172033; border-left:3px solid #a855f7; border-radius:6px; }
  .composer { padding:10px 14px; background:var(--panel); border-top:1px solid #334155; display:flex; flex-direction:column; gap:8px; }
  textarea { width:100%; background:#0f172a; color:var(--text); border:1px solid #475569; border-radius:8px; padding:8px; font-family:inherit; font-size:13px; resize:vertical; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  .card { background:var(--panel); border:1px solid #334155; border-radius:10px; padding:10px 12px; margin-bottom:12px; }
  .card h3 { margin:0 0 8px; font-size:13px; color:var(--accent); display:flex; justify-content:space-between; }
  .bar-bg { height:7px; background:#0f172a; border-radius:4px; overflow:hidden; margin:3px 0 7px; }
  .bar-fg { height:100%; background:linear-gradient(90deg,#0ea5e9,#22c55e); }
  .bar-fg.warn { background:linear-gradient(90deg,#f59e0b,#ef4444); }
  .item { font-size:12px; padding:5px 7px; background:#0f172a; border-radius:6px; margin-bottom:5px; border-left:3px solid #38bdf8; }
  .item.src-T { border-left-color:var(--warn); }
  .item.src-A { border-left-color:#a855f7; }
  .pill { font-size:10px; padding:1px 5px; border-radius:4px; background:#334155; color:#cbd5e1; margin-right:4px; }
  pre { margin:0; font-size:11px; color:#cbd5e1; white-space:pre-wrap; }
</style>
</head>
<body>
<div class="left">
  <div class="topbar">
    <strong>MemKernel</strong>
    <span id="eleganceBadge" class="badge ok">Elegance</span>
    <select id="capSel" title="Physical Capacity (KB)" onchange="updateOpts()">
      <option value="32">32 KB</option>
      <option value="64">64 KB</option>
      <option value="128" selected>128 KB</option>
      <option value="256">256 KB</option>
      <option value="512">512 KB</option>
      <option value="1024">1 MB</option>
      <option value="4096">4 MB</option>
    </select>
    <input id="modelInp" style="width:170px;" placeholder="model name" onchange="updateOpts()"/>
    <select id="modeSel" onchange="updateOpts()">
      <option value="chat">Chat</option>
      <option value="coding">Software Eng</option>
    </select>
    <label style="font-size:12px;">win:<input id="winInp" type="number" min="0" max="20" style="width:48px;margin-left:3px;" onchange="updateOpts()"/></label>
    <label style="font-size:12px;">rec:<input id="recInp" type="number" min="1" max="20" style="width:48px;margin-left:3px;" onchange="updateOpts()"/></label>
    <button onclick="doSleep()">Sleep (Next Day)</button>
    <button onclick="doReset()">Reset</button>
  </div>
  <div id="errBar" class="errbar" role="alert" hidden></div>
  <div id="chatlog" class="chatlog"></div>
  <div class="composer">
    <textarea id="userBox" rows="2" placeholder="Message MemKernel (Enter to send, Shift+Enter for newline)..."></textarea>
    <textarea id="toolBox" rows="2" placeholder="[Optional] Untrusted [T] tool / CI / subagent output (U > T > A isolated)..."></textarea>
    <div class="row">
      <label style="font-size:12px;"><input id="cmpChk" type="checkbox"/> Side-by-side NoMem compare</label>
      <button id="sendBtn" class="primary" onclick="sendMsg()" style="margin-left:auto;">Send</button>
    </div>
  </div>
</div>
<div class="right">
  <div class="card"><h3>Initial Persona Prompt <button onclick="updateOpts()" style="font-size:11px;padding:2px 8px;">Apply</button></h3><textarea id="personaBox" rows="2" placeholder="Initial assistant persona prompt..."></textarea></div>
  <div class="card"><h3>Fixed-Byte 5-Zone Layout <span id="dayLbl">Day 1</span></h3><div id="byteBox"></div></div>
  <div class="card"><h3>3-Section &lt;profile&gt; (Pure CPU)</h3><div id="profBox"></div></div>
  <div class="card"><h3>0-Decode Reranker Gate Trace</h3><div id="traceBox"></div></div>
  <div class="card" id="docsCard" hidden><h3>Docs <span id="docsCnt"></span></h3><div id="docsBox"></div></div>
  <div class="card"><h3>Active Memory Items <span id="itemCnt">0</span></h3><div id="itemsBox"></div></div>
</div>
<script>
const $ = id => document.getElementById(id);
function esc(s){ return (s||"").replace(/[&<>"]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function bar(label, cur, cap){
  const pct = cap ? Math.min(100, Math.round(cur*100/cap)) : 0;
  return `<div style="font-size:11px;display:flex;justify-content:space-between;"><span>${label}</span><span>${cur} / ${cap} (${pct}%)</span></div>
          <div class="bar-bg"><div class="bar-fg ${pct>85?'warn':''}" style="width:${pct}%"></div></div>`;
}
function renderState(st){
  $("capSel").value = String(st.capacity_kb);
  $("modelInp").value = st.model || "";
  $("modeSel").value = st.mode || "chat";
  $("winInp").value = st.window_k;
  $("recInp").value = st.max_recalled_items;
  if (document.activeElement !== $("personaBox")) $("personaBox").value = st.persona_prompt || "";
  const el = st.elegance || {};
  $("eleganceBadge").textContent = `re.*=${el.re_calls}/${el.max_re_calls} · ${el.core_lines}L`;
  const s = st.session || {};
  $("errBar").hidden = !s.write_error_count;
  $("errBar").textContent = `Storing memories failed ${s.write_error_count} times. Last error: ${s.last_write_error}`;
  const u = s.usage || {};
  $("dayLbl").textContent = `Day ${s.day||1} · ${st.capacity_kb}KB · ${Math.round((u.pressure||0)*100)}%`;
  $("byteBox").innerHTML = u.pages ? (
    bar("Pages (52B)", u.pages[0], u.pages[1]) +
    bar("Dense Index (136B)", u.index[0], u.index[1]) +
    bar("Items (28B)", u.items[0], u.items[1]) +
    bar("Entities (14B)", u.ents[0], u.ents[1]) +
    bar("Edges (4B)", u.edges[0], u.edges[1]) +
    bar("Name Arena (B)", u.name_bytes[0], u.name_bytes[1]) +
    `<div style="font-size:11px;color:#94a3b8;">Layout: ${u.layout_bytes} / ${u.capacity_bytes} B · turns_since_sleep=${s.turns_since_sleep}</div>`
  ) : "";
  const p = s.profile || {};
  $("profBox").innerHTML =
    `<div><strong style="font-size:11px;color:#bae6fd;">User Core</strong>` + (p.user_core||[]).map(x=>`<div class="item">${esc(x)}</div>`).join("") + `</div>` +
    `<div><strong style="font-size:11px;color:#d8b4fe;">Assistant Identity</strong>` + (p.assistant_identity||[]).map(x=>`<div class="item src-A">${esc(x)}</div>`).join("") + `</div>` +
    (p.style_focus ? `<div><strong style="font-size:11px;color:#86efac;">Style & Focus</strong><div class="item">${esc(p.style_focus)}</div></div>` : "");
  const tr = st.last_trace || {};
  $("traceBox").innerHTML = tr.candidates ? (
    `<div style="font-size:11px;color:#94a3b8;margin-bottom:6px;">kept ${tr.n_kept}/${tr.n_candidates} · tau=${tr.tau_rel} · tok=${tr.used_tokens}</div>` +
    tr.candidates.slice(0,10).map(c=>`<div class="item src-${c.src}"><span class="pill">rr=${c.rerank}</span><span class="pill">${c.src}/${c.tier}</span>${esc(c.text)}</div>`).join("")
  ) : `<pre>(no retrieval trace yet)</pre>`;
  const docs = st.docs;
  $("docsCard").hidden = !docs;
  if (docs) {
    const got = (tr.docs || {}).loaded || [];
    $("docsCnt").textContent = `${docs.files.length} files · ` + (docs.prefix ? "all in every prompt" : `${docs.n_lines} lines${docs.n_facts ? ` · ${docs.n_facts} facts` : ""}`);
    $("docsBox").innerHTML =
      `<div style="font-size:11px;color:#94a3b8;margin-bottom:6px;">${docs.prefix ? `${docs.all_tokens} tokens at the start of each prompt` : `loaded for the last answer: ${(tr.docs||{}).n_tokens||0} tokens` + (docs.all_tokens ? ` (all docs: ${docs.all_tokens}, too many for docs.prefix_budget)` : "")}</div>` +
      got.map(d=>`<div class="item">${esc(d.file)}${d.heading ? " # " + esc(d.heading) : ""}${d.facts ? ` <span class="pill">${d.facts} facts</span>` : ""}${d.cut ? ' <span class="pill">cut</span>' : ""}</div>`).join("") +
      (docs.skipped.length ? `<details style="font-size:11px;color:#94a3b8;"><summary>${docs.skipped.length} files not indexed</summary>${docs.skipped.map(x=>`<div>${esc(x)}</div>`).join("")}</details>` : "");
  }
  const items = s.active_items || [];
  $("itemCnt").textContent = items.length;
  $("itemsBox").innerHTML = items.slice(0, 60).map(it=>`<div class="item src-${it.src}"><span class="pill">#${it.item_id}</span><span class="pill">${it.src}/${it.owner}/${it.tier}</span><span class="pill">d${it.day}</span>${esc(it.text)}</div>`).join("");
  $("chatlog").innerHTML = (st.history||[]).map(h=>`
    <div class="turn">
      <div class="meta"><span>Day ${h.day} · ${esc(h.model)}</span><span>ptok=${h.prompt_tokens} ctok=${h.completion_tokens}</span><span>${h.latency_ms}ms</span><span>recalled=${(h.recalled||[]).length}</span>${h.docs ? `<span>docs=${h.docs.loaded.length}</span>` : ""}</div>
      <div class="u-msg"><strong>User:</strong> ${esc(h.user)}</div>
      ${h.tool ? `<div class="t-msg">[T] ${esc(h.tool)}</div>` : ""}
      <div class="a-msg"><strong>MemKernel:</strong> ${esc(h.reply)}</div>
      ${h.nomem ? `<div class="nomem-box"><div class="meta"><span>NoMem baseline · ptok=${h.nomem.prompt_tokens} · ${h.nomem.latency_ms}ms</span></div><div class="a-msg">${esc(h.nomem.reply)}</div></div>` : ""}
    </div>`).join("");
  $("chatlog").scrollTop = $("chatlog").scrollHeight;
}
async function api(path, body){
  const r = await fetch(path, body ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)} : {});
  const d = await r.json();
  if(!r.ok) throw new Error(d.error || r.statusText);
  return d;
}
async function refresh(){ renderState(await api("/api/state")); }
async function act(request){
  try { renderState(await request()); } catch(e){ alert(e.message); await refresh(); }
}
function updateOpts(){
  return act(() => api("/api/options", {
    capacity_kb: parseInt($("capSel").value, 10),
    model: $("modelInp").value,
    mode: $("modeSel").value,
    persona_prompt: $("personaBox").value,
    window_k: parseInt($("winInp").value || "4", 10),
    max_recalled_items: parseInt($("recInp").value || "8", 10),
  }));
}
async function sendMsg(){
  const u = $("userBox").value.trim(); if(!u) return;
  $("sendBtn").disabled = true;
  try{
    const res = await api("/api/chat", {user:u, tool:$("toolBox").value, compare_nomem:$("cmpChk").checked});
    $("userBox").value = ""; $("toolBox").value = "";
    renderState(res.state);
  } catch(e){ alert(e.message); } finally { $("sendBtn").disabled = false; }
}
function doSleep(){ return act(async () => (await api("/api/sleep", {})).state); }
function doReset(){ return act(() => api("/api/reset", {})); }
$("userBox").addEventListener("keydown", e=>{ if(e.key==="Enter" && !e.shiftKey){ e.preventDefault(); sendMsg(); }});
history.replaceState(null, "", location.pathname);  // keeps the token out of the address bar
refresh();
</script>
</body>
</html>
"""


def is_loopback(host: str) -> bool:
    """Returns whether only this computer can reach a server that listens on *host*."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def make_handler(app: WebUIApp, token: Optional[str] = None):
    """Returns the request handler class of the web UI.

    Without a *token*, only requests addressed to this computer are answered. With one, every request
    needs it: as `/?token=...` for the page, which then keeps it in a cookie, or as a bearer token.
    """
    class Handler(LocalHandler):
        def _cookie_name(self) -> str:
            return f"memkernel-ui-{self.server.server_address[1]}"  # cookies are shared by all ports of a host

        def _is_token(self, value: str) -> bool:
            return hmac.compare_digest(value.encode("utf-8", "replace"), token.encode("ascii"))

        def _authorize(self, query: str) -> None:
            host = self.headers.get("Host", "").lower()
            if token is None:
                # Names of other sites can point to this computer too (DNS rebinding).
                name = urlsplit(f"//{host}").hostname or ""
                if not is_loopback(name):
                    raise ServiceError(403, "bad Host header")
            else:
                cookies = (c.strip().partition("=") for c in self.headers.get("Cookie", "").split(";"))
                given = [value for name, _, value in cookies if name == self._cookie_name()]
                given.append(self.headers.get("Authorization", "").removeprefix("Bearer "))
                given += parse_qs(query).get("token", [])
                if not any(self._is_token(g) for g in given):
                    raise ServiceError(401, "open the address that `memkernel ui` printed, with its ?token=")
            origin = self.headers.get("Origin")
            if origin is not None and origin.lower() not in (f"http://{host}", f"https://{host}"):
                raise ServiceError(403, "requests from other sites are not accepted")

        def _page(self) -> None:
            headers = {
                "Content-Security-Policy": "frame-ancestors 'none'",  # no clicks through another site's page
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
            }
            if token is not None:
                headers["Set-Cookie"] = f"{self._cookie_name()}={token}; Path=/; HttpOnly; SameSite=Strict"
            self.send_bytes(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8", headers)

        def _get(self, path: str) -> None:
            if path in ("/", "/index.html"):
                self._page()
            elif path == "/api/state":
                self.send_json(200, app.get_state())
            elif path == "/api/usage":
                self.send_json(200, app.get_usage())
            else:
                raise ServiceError(404, "not found")

        def _post(self, path: str) -> None:
            body = self.read_json()
            if path == "/api/chat":
                out = app.chat(
                    body.get("user", ""),
                    tool=body.get("tool", ""),
                    compare_nomem=bool(body.get("compare_nomem", False)),
                )
            elif path == "/api/options":
                out = app.set_options(**{name: body.get(name) for name in OPTIONS})
            elif path == "/api/sleep":
                out = app.sleep_new_day()
            elif path == "/api/reset":
                out = app.reset()
            else:
                raise ServiceError(404, "not found")
            self.send_json(200, out)

        def _serve(self, answer: Callable[[str], None]) -> None:
            path, _, query = self.path.partition("?")
            try:
                try:
                    self._authorize(query)
                    answer(path)
                except ServiceError as e:
                    self.send_json(e.status, {"error": str(e)})
                except OSError:
                    raise
                except Exception as e:
                    self.send_json(400, {"error": str(e)})
            except OSError:
                pass  # the browser went away

        def do_GET(self):
            self._serve(self._get)

        def do_POST(self):
            self._serve(self._post)

    return Handler


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="MemKernel Glass-Box WebUI")
    ap.add_argument("--config", default=None, help="Path to JSON/YAML config file")
    ap.add_argument("--provider", default=None, help="Preset provider (openai_compatible|deepseek|llama_cpp|vllm|opencode_go|mock)")
    ap.add_argument("--capacity-kb", type=int, default=None, help="Physical memory capacity in KB (>= 32)")
    ap.add_argument("--model", default=None, help="Override LLM model")
    ap.add_argument("--host", default="127.0.0.1", help="Address to listen on. Other computers can reach any but the default, so it then needs the token in the printed address")
    ap.add_argument("--port", type=int, default=8847)
    ap.add_argument("--doc-facts", action="store_true", help="Prefer the facts of `memkernel docs facts` over loading sections")
    ap.add_argument("--docs", nargs="+", metavar="DIR", default=None, help="Answer from the Markdown docs in these folders too")
    args = ap.parse_args(argv)

    if args.config:
        cfg = MemKernelConfig.from_file(args.config)
    else:
        cfg = MemKernelConfig.from_preset(args.capacity_kb or 128, provider=args.provider or "openai_compatible")
    cfg.apply_env_overrides()
    if args.capacity_kb is not None:
        cfg.store = StoreConfig(capacity_kb=args.capacity_kb)
    if args.model:
        cfg.llm.model = args.model
        cfg.session.model = args.model

    if args.docs:
        cfg.docs.roots = args.docs
    if args.doc_facts:
        cfg.docs.facts = True

    app = WebUIApp(cfg, lazy_retrieval=(cfg.llm.provider == "mock"))
    token = None if is_loopback(args.host) else secrets.token_urlsafe(32)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app, token))
    name = socket.gethostname() if args.host in ("", "0.0.0.0") else args.host
    url = f"http://{name}:{srv.server_address[1]}/" + (f"?token={token}" if token else "")
    C.log(
        f"MemKernel Glass-Box WebUI listening on {url} "
        f"(provider={cfg.llm.provider}, model={cfg.llm.model}, capacity={cfg.store.capacity_kb} KB)"
    )
    if token:
        C.log("warning: other computers can reach this address, and the connection is not encrypted")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        app.close()


if __name__ == "__main__":
    main()
