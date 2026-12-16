"""AHGD V3 AI Engineering Layer.

Provides representative Australian SA2 health geography data, pluggable
zero-dependency LLM providers, safety/SQL/privacy guardrails, hybrid BM25 +
TF-IDF RRF retrieval, safe NL-to-SQL translation, a tool-using health geography
agent, and a spec-compliant stdio MCP server.
"""

from __future__ import annotations

from typing import Any

from src.ai.agent import (
    AGENT_TOOL_SCHEMAS,
    AHGDHealthAgent,
    AgentResponse,
    AgentTrace,
    Citation,
    ToolStep,
)
from src.ai.grounding import verify_numeric_grounding
from src.ai.guardrails import (
    ALLOWED_TABLES,
    MAX_SQL_LIMIT,
    REDACTED_MARKER,
    SMALL_CELL_THRESHOLD,
    GuardrailResult,
    check_privacy_suppression,
    check_prompt_safety,
    validate_readonly_sql,
)
from src.ai.nl2sql import SAFE_SQLITE_FUNCTIONS, NL2SQLEngine, SQLQueryResult
from src.ai.providers import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENAI_MODEL,
    AnthropicProvider,
    GeminiProvider,
    LLMProvider,
    LLMResponse,
    LocalHeuristicProvider,
    OpenAICompatibleProvider,
    ToolCall,
    ToolTurnResponse,
    get_provider,
)
from src.ai.retrieval import HybridRetriever, RetrievalHit
from src.ai.sample_data import (
    INDICATOR_METADATA,
    REMOTENESS_CATEGORIES,
    SAMPLE_SA2_RECORDS,
    SENSITIVE_CLINICAL_FIELDS,
    SMALL_CELL_SA2_CODES,
    STATE_NAMES,
    TABLE_SCHEMAS,
    create_sqlite_db,
    export_dataset_json,
    get_indicator_metadata,
    get_public_records,
    get_sample_records,
    get_small_cell_sa2_codes,
)


def __getattr__(name: str) -> Any:
    """Lazy-load MCP server exports to avoid runpy RuntimeWarning on -m invocation."""
    if name in ("AHGDMCPServer", "handle_request"):
        from src.ai import mcp_server

        return getattr(mcp_server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Sample data
    "SAMPLE_SA2_RECORDS",
    "INDICATOR_METADATA",
    "STATE_NAMES",
    "REMOTENESS_CATEGORIES",
    "TABLE_SCHEMAS",
    "SENSITIVE_CLINICAL_FIELDS",
    "SMALL_CELL_SA2_CODES",
    "get_sample_records",
    "get_public_records",
    "get_small_cell_sa2_codes",
    "get_indicator_metadata",
    "create_sqlite_db",
    "export_dataset_json",
    # Providers
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_ANTHROPIC_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "LLMProvider",
    "LLMResponse",
    "ToolCall",
    "ToolTurnResponse",
    "LocalHeuristicProvider",
    "OpenAICompatibleProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "get_provider",
    # Guardrails
    "ALLOWED_TABLES",
    "MAX_SQL_LIMIT",
    "REDACTED_MARKER",
    "SMALL_CELL_THRESHOLD",
    "GuardrailResult",
    "check_prompt_safety",
    "validate_readonly_sql",
    "check_privacy_suppression",
    # Retrieval
    "HybridRetriever",
    "RetrievalHit",
    # NL-to-SQL
    "SAFE_SQLITE_FUNCTIONS",
    "NL2SQLEngine",
    "SQLQueryResult",
    # Agent
    "AGENT_TOOL_SCHEMAS",
    "AHGDHealthAgent",
    "AgentResponse",
    "AgentTrace",
    "ToolStep",
    "Citation",
    "verify_numeric_grounding",
    # MCP server
    "AHGDMCPServer",
    "handle_request",
]
