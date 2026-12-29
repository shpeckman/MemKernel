"""A real memory service for service.spec.ts: hash embeddings, a scripted extraction model, one superseded fact.

usage: service.py DATA_DIR PROJECT. Prints its port and runs until stdin is closed.
"""
import re
import sys
import threading

from memkernel.config import MemKernelConfig
from memkernel.serve import MemoryService, make_server


def extract(messages, kwargs):
    """Turns every `[U] X is Y.` line into one fact about the user, and tool text into one [T] fact."""
    text = messages[-1]["content"]
    if kwargs.get("schema_name") == "memkernel_memory_ops":
        return {"ops": [
            {"op": "ADD", "fact": fact, "src": "U", "owner": "user", "tier": "core",
             "entities": fact.split()[:2], "target_ids": [], "turn_indices": [int(turn)]}
            for turn, fact in re.findall(r"\[turn=(\d+)\][^\n]*\[U\] (.*?\bis\b.*)", text)
        ]}
    if kwargs.get("schema_name") == "memkernel_tool_ops":
        return {"ops": [{"fact": text.split("[T]:\n", 1)[1][:80], "entities": ["tool"]}]}
    return {"ops": []}


data_dir, project = sys.argv[1:]
config = MemKernelConfig.from_preset(64, provider="mock")
config.retrieval.backend = "cpu_hash"
service = MemoryService(config, data_dir, commit_delay=60, mock_handler=extract)
store = service.project(project).session.store
old = store.write_item("The relay port is 7010.", src="U", owner="user", tier="durable", entities=["relay"])
store.advance_day()
store.supersede_items([old], "The relay port is 7020.", entities=["relay"])

server = make_server(service, 0)
threading.Thread(target=server.serve_forever, daemon=True).start()
print(server.server_address[1], flush=True)
sys.stdin.read()
server.shutdown()
server.server_close()
service.close()
