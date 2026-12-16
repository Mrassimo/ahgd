"""Model Context Protocol (MCP) server for AHGD V3 over stdio JSON-RPC 2.0.

Implemented with pure Python standard library so it integrates directly with
Claude Desktop, Cursor, or Antigravity via ``python3 -m src.ai.mcp_server``
and also exposes ``handle_request(request_dict)`` for deterministic unit tests.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from typing import Any

from src.ai.agent import AHGDHealthAgent
from src.ai.sample_data import INDICATOR_METADATA, TABLE_SCHEMAS

MCP_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_MCP_PROTOCOL_VERSIONS: frozenset[str] = frozenset(
    {"2025-06-18", "2024-11-05"}
)
SERVER_INFO = {
    "name": "ahgd-health-geography",
    "version": "3.0.0",
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "query_health_sql",
        "description": (
            "Execute a validated, read-only SQLite SELECT query against AHGD "
            "tables (master_health_record, indicator_metadata). Enforces strict "
            "SELECT-only governance and LIMIT <= 100."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "Read-only SQL SELECT query.",
                }
            },
            "required": ["sql"],
        },
    },
    {
        "name": "search_sa2_profiles",
        "description": (
            "Hybrid lexical retrieval (BM25 + TF-IDF cosine fused via Reciprocal "
            "Rank Fusion, with optional dense embeddings) over Australian SA2 "
            "health profiles and indicator metadata."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "top_k": {
                    "type": "integer",
                    "description": "Number of top hits to return (1-20).",
                    "default": 5,
                },
                "state_code": {
                    "type": "string",
                    "description": "Optional Australian state/territory filter (e.g. NSW, VIC, NT).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "compare_regions",
        "description": (
            "Compare socio-economic, primary care, chronic disease, and "
            "avoidable hospitalisation indicators between two SA2 regions, "
            "states/territories, or ABS remoteness categories."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "region_a": {
                    "type": "string",
                    "description": "First region (SA2 name/code, state code, or remoteness category).",
                },
                "region_b": {
                    "type": "string",
                    "description": "Second region (SA2 name/code, state code, or remoteness category).",
                },
            },
            "required": ["region_a", "region_b"],
        },
    },
    {
        "name": "detect_equity_gaps",
        "description": (
            "Detect statistically anomalous SA2 regions (z-score outliers) "
            "experiencing disproportionate health burden or socio-economic disadvantage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "description": "Indicator column name (default: avoidable_hospitalisations_per_100k).",
                    "default": "avoidable_hospitalisations_per_100k",
                },
                "z_threshold": {
                    "type": "number",
                    "description": "Absolute z-score threshold (default: 1.5).",
                    "default": 1.5,
                },
                "state_code": {
                    "type": "string",
                    "description": "Optional Australian state/territory filter (e.g. SA, NSW, NT).",
                },
                "remoteness_category": {
                    "type": "string",
                    "description": "Optional ABS remoteness category filter (e.g. Remote, Very Remote).",
                },
            },
        },
    },
    {
        "name": "ask_health_agent",
        "description": (
            "Ask a natural-language Australian health geography question. Runs "
            "the full guardrailed AHGD V3 multi-tool agent with execution trace "
            "and grounded citations."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Natural-language analytical question.",
                }
            },
            "required": ["question"],
        },
    },
]

RESOURCE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "uri": "ahgd://schema/master_health_record",
        "name": "AHGD Master Health Record Schema",
        "description": (
            "Column definitions and indicator metadata for the AHGD V3 "
            "SA2-level master_health_record analytical table."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "ahgd://summary/national",
        "name": "AHGD National SA2 Health Summary",
        "description": (
            "National and state-level aggregated health, primary care, "
            "climate, and SEIFA socio-economic summary across all 60 SA2s."
        ),
        "mimeType": "application/json",
    },
]


def _json_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _json_error(
    req_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class AHGDMCPServer:
    """Spec-compliant MCP server exposing AHGD V3 tools and resources."""

    def __init__(self, agent: AHGDHealthAgent | None = None) -> None:
        self.agent = agent if agent is not None else AHGDHealthAgent()

    def _call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if name == "query_health_sql":
            sql = str(arguments.get("sql", ""))
            res = self.agent.nl2sql.execute_sql(sql, question="MCP direct SQL")
            payload = dataclasses.asdict(res)
            return {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": res.blocked,
            }

        if name == "search_sa2_profiles":
            query = str(arguments.get("query", ""))
            top_k = max(1, min(int(arguments.get("top_k", 5)), 20))
            state_code = arguments.get("state_code")
            hits = self.agent.semantic_search_profiles(
                query=query, top_k=top_k, state_code=state_code
            )
            payload = [dataclasses.asdict(h) for h in hits]
            return {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": False,
            }

        if name == "compare_regions":
            region_a = str(arguments.get("region_a", ""))
            region_b = str(arguments.get("region_b", ""))
            comp = self.agent.compare_regions(region_a, region_b)
            return {
                "content": [{"type": "text", "text": json.dumps(comp, indent=2)}],
                "isError": not bool(comp.get("found")),
            }

        if name == "detect_equity_gaps":
            metric = str(
                arguments.get("metric", "avoidable_hospitalisations_per_100k")
            )
            z_threshold = float(arguments.get("z_threshold", 1.5))
            result = self.agent.detect_health_anomalies(
                metric=metric,
                z_threshold=z_threshold,
                state_code=arguments.get("state_code"),
                remoteness_category=arguments.get("remoteness_category"),
            )
            return {
                "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                "isError": False,
            }

        if name == "ask_health_agent":
            question = str(arguments.get("question", ""))
            resp = self.agent.ask(question)
            payload = dataclasses.asdict(resp)
            return {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": resp.blocked,
            }

        raise KeyError(f"Unknown tool '{name}'.")

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "ahgd://schema/master_health_record":
            schema_payload = {
                "table": "master_health_record",
                "columns": [
                    {"name": col, "type": dtype}
                    for col, dtype in TABLE_SCHEMAS["master_health_record"]
                ],
                "indicators": INDICATOR_METADATA,
            }
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(schema_payload, indent=2),
                    }
                ]
            }

        if uri == "ahgd://summary/national":
            national_sql = (
                "SELECT COUNT(*) AS sa2_count, SUM(population_total) AS total_population, "
                "ROUND(AVG(seifa_irsd_score), 1) AS avg_seifa_irsd, "
                "ROUND(AVG(diabetes_prevalence), 2) AS avg_diabetes_pct, "
                "ROUND(AVG(mental_health_rate), 2) AS avg_mental_health_pct, "
                "ROUND(AVG(avoidable_hospitalisations_per_100k), 1) AS avg_avoidable_hosp, "
                "ROUND(AVG(life_expectancy), 2) AS avg_life_expectancy "
                "FROM master_health_record LIMIT 1"
            )
            nat_res = self.agent.nl2sql.execute_sql(national_sql)
            state_summary = self.agent.get_state_summary()
            summary_payload = {
                "national": nat_res.rows[0] if nat_res.rows else {},
                "by_state": state_summary,
            }
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(summary_payload, indent=2),
                    }
                ]
            }

        raise KeyError(f"Unknown resource URI '{uri}'.")

    def handle_request(
        self, request: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP request dict.

        Returns ``None`` for JSON-RPC notifications (requests without ``id``).
        """
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return _json_error(
                request.get("id") if isinstance(request, dict) else None,
                -32600,
                "Invalid Request: expected JSON-RPC 2.0 object.",
            )

        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params") or {}

        # Notifications carry no id and expect no response.
        if method == "notifications/initialized" or (
            req_id is None and isinstance(method, str) and method.startswith("notifications/")
        ):
            return None

        if method == "ping":
            return _json_response(req_id, {})

        if method == "initialize":
            requested_version = (
                params.get("protocolVersion") if isinstance(params, dict) else None
            )
            negotiated_version = (
                requested_version
                if isinstance(requested_version, str)
                and requested_version in SUPPORTED_MCP_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return _json_response(
                req_id,
                {
                    "protocolVersion": negotiated_version,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": SERVER_INFO,
                },
            )

        if method == "tools/list":
            return _json_response(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            if not isinstance(params, dict):
                return _json_error(req_id, -32602, "Invalid params: expected JSON object.")
            tool_name = params.get("name")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _json_error(req_id, -32602, "Missing required parameter 'name'.")
            if not isinstance(arguments, dict):
                return _json_error(
                    req_id, -32602, "Invalid parameter 'arguments': expected JSON object."
                )
            try:
                result = self._call_tool(tool_name, arguments)
                return _json_response(req_id, result)
            except KeyError as exc:
                err_msg = str(exc.args[0]) if exc.args else f"Unknown tool '{tool_name}'."
                return _json_response(
                    req_id,
                    {
                        "content": [{"type": "text", "text": err_msg}],
                        "isError": True,
                    },
                )
            except Exception as exc:
                return _json_response(
                    req_id,
                    {
                        "content": [
                            {"type": "text", "text": f"Tool execution error: {exc}"}
                        ],
                        "isError": True,
                    },
                )

        if method == "resources/list":
            return _json_response(req_id, {"resources": RESOURCE_DEFINITIONS})

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str):
                return _json_error(req_id, -32602, "Missing required parameter 'uri'.")
            try:
                result = self._read_resource(uri)
                return _json_response(req_id, result)
            except KeyError as exc:
                err_msg = str(exc.args[0]) if exc.args else f"Unknown resource URI '{uri}'."
                return _json_error(req_id, -32602, err_msg)

        return _json_error(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(self) -> None:
        """Run the newline-delimited JSON-RPC 2.0 loop over stdin/stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err = _json_error(None, -32700, f"Parse error: {exc}")
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue

            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


_DEFAULT_SERVER: AHGDMCPServer | None = None


def handle_request(request: dict[str, Any]) -> dict[str, Any] | None:
    """Module-level convenience wrapper delegating to a shared MCP server instance."""
    global _DEFAULT_SERVER
    if _DEFAULT_SERVER is None:
        _DEFAULT_SERVER = AHGDMCPServer()
    return _DEFAULT_SERVER.handle_request(request)


if __name__ == "__main__":
    AHGDMCPServer().serve_stdio()
