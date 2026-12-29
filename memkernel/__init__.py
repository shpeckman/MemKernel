"""MemKernel: Configurable fixed-byte semantic paging memory kernel for frontier LLM agents."""
from __future__ import annotations

import sysconfig
from importlib.util import find_spec
from pathlib import Path

__version__ = "1.4.0"


def _require_native() -> None:
    """Raises an ImportError with instructions when `memkernel._native` is not there for this Python."""
    if find_spec("memkernel._native") is None:
        raise ImportError(
            f"memkernel._native is missing: no _native{sysconfig.get_config_var('EXT_SUFFIX')} in {Path(__file__).resolve().parent}. "
            "Install a wheel from the releases page, or build cpp/ with this Python as described in README.md.",
            name="memkernel._native",
        )


_require_native()

from .common import audit_elegance
from .config import (
    LLMConfig,
    MemKernelConfig,
    OpsConfig,
    RetrievalConfig,
    SessionConfig,
    StoreConfig,
)
from .embed import (
    CharTokenizer,
    HashEmbedder,
    LexReranker,
    LlamaCppEmbedder,
    LlamaCppReranker,
    LlamaCppTokenizer,
    OpenAIEmbeddingClient,
    build_retrieval_stack,
)
from .llm import (
    BillingViolationError,
    LLMRequestError,
    LLMResponse,
    MockLLMBackend,
    OpenAICompatibleClient,
    OpenCodeGoClient,
    build_llm_client,
)
from .ops import (
    MicroBatchUpdater,
    NightlyConsolidator,
    ToolChannelIngestor,
    Turn,
    check_hard_literal_provenance,
)
from .session import ChatTurnResult, LRURagStore, MemKernelSession, SubagentBrief
from .store import (
    InvariantError,
    ItemKind,
    ItemOwner,
    ItemSrc,
    ItemStatus,
    ItemTier,
    MemKernelStore,
    ReadHit,
    SourceLockError,
    StoreLayout,
    TxBudgetError,
    WriteRejectedError,
    compute_layout,
)

__all__ = [
    "__version__",
    "audit_elegance",
    "MemKernelConfig",
    "StoreConfig",
    "LLMConfig",
    "RetrievalConfig",
    "OpsConfig",
    "SessionConfig",
    "MemKernelStore",
    "StoreLayout",
    "ReadHit",
    "ItemKind",
    "ItemSrc",
    "ItemOwner",
    "ItemTier",
    "ItemStatus",
    "InvariantError",
    "SourceLockError",
    "WriteRejectedError",
    "TxBudgetError",
    "compute_layout",
    "LLMResponse",
    "LLMRequestError",
    "BillingViolationError",
    "OpenAICompatibleClient",
    "OpenCodeGoClient",
    "MockLLMBackend",
    "build_llm_client",
    "CharTokenizer",
    "HashEmbedder",
    "LexReranker",
    "LlamaCppTokenizer",
    "LlamaCppEmbedder",
    "LlamaCppReranker",
    "OpenAIEmbeddingClient",
    "build_retrieval_stack",
    "Turn",
    "MicroBatchUpdater",
    "ToolChannelIngestor",
    "NightlyConsolidator",
    "check_hard_literal_provenance",
    "MemKernelSession",
    "LRURagStore",
    "ChatTurnResult",
    "SubagentBrief",
]
