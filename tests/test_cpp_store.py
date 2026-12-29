"""Native C++ core store tests: miniz .npz <-> NumPy round-trip, concurrent reads/writes, and pure-C11 ABI."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.store import MemKernelStore

ROOT = Path(__file__).resolve().parent.parent


def test_cpp_store_operations_and_npz_numpy_roundtrip(tmp_path: Path):
    cfg = StoreConfig(capacity_kb=64, use_reranker=True, low_water_archive=0.75)
    st = MemKernelStore(CharTokenizer(), HashEmbedder(), LexReranker(), config=cfg)

    st.advance_day(1)
    i0 = st.write_item("User lives in Kyoto and works on svc-auth port 54321.", src="U", owner="user", tier="core", entities=["user", "Kyoto", "svc-auth"])
    st.write_item("Colleague Maya manages atlas-gw.", src="U", owner="other", tier="durable", entities=["Maya", "atlas-gw"])
    st.write_item("Service atlas-gw forwards traffic to svc-auth.", src="U", owner="user", tier="durable", entities=["atlas-gw", "svc-auth"])
    st.write_item("Assistant suggested testing curl on port 8080.", src="A", owner="assistant", tier="event", entities=["assistant", "svc-auth"])
    st.write_style_focus("Direct concise technical responses.")
    st.advance_day(3)
    st.write_tool_output("CI run #4021 failed with ERR_TIMEOUT in module auth/jwt.py", event_label="ci_4021", entities=["svc-auth"])
    st.advance_day(5)
    st.supersede_items([i0], "User moved to Osaka and svc-auth runs on port 54322.", src="U", owner="user", tier="core", entities=["user", "Osaka", "svc-auth"])
    st.verify_invariants()

    # Save via C++ miniz .npz writer -> verify NumPy np.load reads every zone cleanly
    snap_path = tmp_path / "cpp_store.npz"
    st.save(snap_path)
    with np.load(snap_path) as data:
        for required in ("pages", "idx_vecs", "idx_meta", "items", "ents", "name_arena", "edges", "meta_json"):
            assert required in data, f"missing {required} in .npz"

    # Re-compress via NumPy savez_compressed -> verify C++ miniz reader loads it with identical hash
    numpy_path = tmp_path / "numpy_recompressed.npz"
    with np.load(snap_path) as data:
        np.savez_compressed(numpy_path, **{k: data[k] for k in data.files})

    reloaded_cpp = MemKernelStore.from_file(snap_path, CharTokenizer(), HashEmbedder(), LexReranker())
    reloaded_np = MemKernelStore.from_file(numpy_path, CharTokenizer(), HashEmbedder(), LexReranker())
    assert reloaded_cpp.snapshot_hash() == st.snapshot_hash()
    assert reloaded_np.snapshot_hash() == st.snapshot_hash()
    assert reloaded_cpp.build_profile_sections() == st.build_profile_sections()


def test_cpp_store_multithreaded_concurrent_reads_and_writes():
    st = MemKernelStore(CharTokenizer(), HashEmbedder(), LexReranker(), config=StoreConfig(capacity_kb=64))
    for i in range(10):
        st.write_item(f"Initial fact #{i} about svc-core port {50000 + i}.", src="U", owner="user", tier="durable", entities=["svc-core"])

    errors: list[Exception] = []

    def reader():
        try:
            for _ in range(40):
                hits = st.read("svc-core port 50003", record_hits=False)
                assert isinstance(hits, list)
        except Exception as e:
            errors.append(e)

    def writer():
        try:
            for i in range(25):
                st.write_item(f"Concurrent event #{i} for svc-core.", src="U", owner="user", tier="event", entities=["svc-core"])
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=writer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    st.verify_invariants()


def test_c11_abi_binary():
    if sys.platform == "win32":
        candidates = [
            ROOT / "build" / "win" / "test_capi.exe",
            ROOT / "build" / "win" / "Release" / "test_capi.exe",
        ]
    elif sys.platform == "darwin":
        candidates = [
            ROOT / "build" / "macos" / "test_capi",
        ]
    else:
        candidates = [
            ROOT / "build" / "linux" / "test_capi",
        ]
    bin_path = next((p for p in candidates if p.exists()), None)
    if bin_path is None:
        pytest.skip(f"test_capi binary not built in {[str(c) for c in candidates]}")

    env = os.environ.copy()
    if sys.platform == "win32":
        extra_dirs = [
            bin_path.parent,
            ROOT.parent / "llama.cpp" / "build-memkernel-win" / "bin",
            ROOT.parent / "llama.cpp" / "build-memkernel-win" / "bin" / "Release",
        ]
        cuda_path = env.get("CUDA_PATH", "").strip()
        if cuda_path:
            extra_dirs.extend([Path(cuda_path) / "bin", Path(cuda_path) / "bin" / "x64"])
        else:
            cuda_base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
            if cuda_base.is_dir():
                for v in sorted(cuda_base.iterdir(), reverse=True):
                    extra_dirs.extend([v / "bin", v / "bin" / "x64"])
        prefix = os.pathsep.join(str(d) for d in extra_dirs if d.is_dir())
        if prefix:
            env["PATH"] = prefix + os.pathsep + env.get("PATH", "")

    res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False, env=env)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "ALL C11 ABI & CONCURRENCY CHECKS PASSED" in res.stdout


_LOCKED_CALLS = """
import json, sys, threading, time
from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.store import MemKernelStore

in_write = threading.Event()

class SlowEmbedder(HashEmbedder):
    def embed_names(self, texts):
        in_write.set()  # the transaction below holds the Store write lock here
        time.sleep(0.05)
        return super().embed_names(texts)

st = MemKernelStore(CharTokenizer(), SlowEmbedder(), LexReranker(), config=StoreConfig(capacity_kb=64))
native = st._native
iid = st.write_item("Alice owns svc-a.", src="U", owner="user", tier="durable", entities=["alice"])
calls = {
    "cur_day": lambda: native.cur_day,
    "tick": lambda: native.tick,
    "style_item_id": lambda: native.style_item_id,
    "snapshot_bytes": native.snapshot_bytes,
    "pressure": native.pressure,
    "usage_json": native.usage_json,
    "counters": native.counters,
    "get_entity_name": lambda: native.get_entity_name(0),
    "item_entities": lambda: native.item_entities(iid),
    "item_canonical_ids": lambda: native.item_canonical_ids(iid),
    "is_history_item": lambda: native.is_history_item(iid),
    "dirty_canonical_clusters": native.dirty_canonical_clusters,
    "clear_dirty_flags": native.clear_dirty_flags,
    "compact_name_arena": native.compact_name_arena,
    "gc_orphan_entities": native.gc_orphan_entities,
    "evict_to_low_water": native.evict_to_low_water,
    "shadow_price": native.shadow_price,
    "eviction_key": lambda: native.eviction_key(iid),
    "advance_day": native.advance_day,
    "transaction": lambda: (native.begin_tx(), native.rollback_tx()),
}
for letter, (name, call) in zip("abcdefghijklmnopqrstuvwxyz", calls.items(), strict=False):
    person = "Person" + letter * 3  # no digits: names with literals are not embedded
    print(name, flush=True)
    in_write.clear()

    def write():
        with st.transaction():
            st.write_item(f"{person} joined the team.", src="U", owner="user", tier="durable", entities=[person])

    writer = threading.Thread(target=write)
    writer.start()
    assert in_write.wait(10), "the write never reached the embedder"
    call()
    writer.join()
st.verify_invariants()
print("done", flush=True)
"""


def test_store_calls_do_not_deadlock_with_a_write_that_needs_python():
    # In a subprocess: a deadlock here holds the GIL and would hang the whole test run.
    proc = subprocess.Popen(
        [sys.executable, "-c", _LOCKED_CALLS], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        out, err = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        pytest.fail(f"deadlock in Store.{out.split()[-1] if out.split() else '?'}")
    assert proc.returncode == 0, err
    assert out.split()[-1] == "done"
