# AHGD Model Context Protocol (MCP) Server Guide

The AHGD V3 repository ships a local **Model Context Protocol (MCP)** server (`src/ai/mcp_server.py`, using pure-stdlib `stdio` JSON-RPC 2.0 on top of the **Python stdlib + `numpy`** AI suite). It lets AI assistants—such as **Claude Desktop**, **Cursor**, and **Antigravity**—query Australian SA2 health geography data, run hybrid lexical profile searches, compare regions, detect health-equity gaps, and invoke the guarded AHGD Health Agent directly.

> [!NOTE]
> **Illustrative Sample Data:** By default, the MCP server queries the local **60-SA2 curated illustrative sample SQLite store** (`src/ai/sample_data.py`) — **not official ABS/AIHW statistics**. Connecting `src/ai/` to the full 2,473-SA2 DuckDB/Airflow V2 ETL mart is Phase 1 of [ROADMAP.md](./ROADMAP.md).

Everything runs **locally and deterministically without API keys** via the Deterministic Offline Baseline (`AHGD_LLM_PROVIDER=local`), with optional BYOK Native Tool-Calling LLM Agent support via environment variables.

---

## 1. Quick Verification (Local CLI)

Test the server directly from the repository root by piping a JSON-RPC 2.0 `initialize` or `tools/list` message into `python3 -m src.ai.mcp_server`:

```bash
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"cli-test","version":"1.0"}}}\n' \
  | python3 -m src.ai.mcp_server
```

---

## 2. Client Configuration

Replace `/absolute/path/to/ahgd` with the path to your local clone of this repository.

### Claude Desktop

Add the following entry to your `claude_desktop_config.json`:
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "ahgd-health-geography": {
      "command": "python3",
      "args": ["-m", "src.ai.mcp_server"],
      "cwd": "/absolute/path/to/ahgd",
      "env": {
        "PYTHONPATH": "/absolute/path/to/ahgd",
        "AHGD_LLM_PROVIDER": "local"
      }
    }
  }
}
```

### Cursor

Add the same server block to `.cursor/mcp.json` in your project root (or `~/.cursor/mcp.json` globally):

```json
{
  "mcpServers": {
    "ahgd-health-geography": {
      "command": "python3",
      "args": ["-m", "src.ai.mcp_server"],
      "cwd": "/absolute/path/to/ahgd",
      "env": {
        "PYTHONPATH": "/absolute/path/to/ahgd",
        "AHGD_LLM_PROVIDER": "local"
      }
    }
  }
}
```

### Antigravity

Register `ahgd-health-geography` in your Antigravity MCP server configuration using the `stdio` transport:

```json
{
  "mcpServers": {
    "ahgd-health-geography": {
      "command": "python3",
      "args": ["-m", "src.ai.mcp_server"],
      "cwd": "/absolute/path/to/ahgd",
      "env": {
        "PYTHONPATH": "/absolute/path/to/ahgd",
        "AHGD_LLM_PROVIDER": "local"
      }
    }
  }
}
```

> **Optional BYOK LLM Mode:** To enable the Native Tool-Calling LLM Agent inside `ask_health_agent`, set `AHGD_LLM_PROVIDER` to `openai`, `anthropic`, `gemini`, or `ollama` and supply the matching key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `OLLAMA_BASE_URL`) in the `env` block. Never commit real keys to version control.

---

## 3. Exposed MCP Tools

All tool calls pass through AHGD's **2-layer** input prompt screen (regex + semantic classifier), real SQLite defence-in-depth enforcement (`set_authorizer` table/function allowlist, `set_progress_handler` step timeout, strict plain-integer `LIMIT <= 100`, hard `fetchmany` cap), and structural small-cell confidentiality masking following **ABS/AIHW statistical confidentiality practice (`n < 100`)** aligned with Privacy Act 1988 principles (`population_total < 100` -> `"[SUPPRESSED]"`). (By contrast, the browser / Vercel `/api/ask` web demo runs the Client-Side JS Engine with Layer-1 regex guardrails and array filtering.)

| Tool Name | Purpose | Input Arguments |
| :--- | :--- | :--- |
| `query_health_sql` | Executes a validated, read-only SQLite `SELECT` query against `master_health_record` or `indicator_metadata` and returns guarded, privacy-redacted rows. | `sql` (string, required) |
| `search_sa2_profiles` | Runs **Hybrid Lexical Retrieval (BM25 + TF-IDF Cosine fused via Reciprocal Rank Fusion)** over SA2 community profiles and indicator metadata (with optional dense embeddings via `embed_fn` when configured programmatically). | `query` (string, required), `top_k` (integer, optional, default `5`), `state_code` (string, optional) |
| `compare_regions` | Compares health, socio-economic (SEIFA IRSD), healthcare utilisation, and climate indicators between two SA2 regions, states/territories, or ABS remoteness categories. | `region_a` (string, required), `region_b` (string, required) |
| `detect_equity_gaps` | Detects statistically anomalous SA2 regions (z-score outliers) experiencing disproportionate health burden or socio-economic disadvantage. | `metric` (string, optional, default `avoidable_hospitalisations_per_100k`), `z_threshold` (number, optional, default `1.5`) |
| `ask_health_agent` | Runs the full `AHGDHealthAgent` workflow (Native Tool-Calling LLM Agent when BYOK is configured, or Deterministic Offline Baseline locally) with guardrails, structured trace, active small-cell redaction, and cited synthesis. | `question` (string, required) |

---

## 4. Exposed MCP Resources

| Resource URI | MIME Type | Description |
| :--- | :--- | :--- |
| `ahgd://schema/master_health_record` | `application/json` | Canonical column definitions, types, units, and indicator metadata for the `master_health_record` and `indicator_metadata` tables. |
| `ahgd://summary/national` | `application/json` | National and state-level aggregated summary statistics across the 60 curated illustrative SA2 profiles. |

---

## 5. Example JSON-RPC 2.0 Payloads

### List Available Tools (`tools/list`)

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/list",
  "params": {}
}
```

### Call `query_health_sql` (`tools/call`)

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "query_health_sql",
    "arguments": {
      "sql": "SELECT sa2_code, sa2_name, state_code, population_total, avoidable_hospitalisations_per_100k FROM master_health_record WHERE state_code = 'NT' ORDER BY avoidable_hospitalisations_per_100k DESC LIMIT 5"
    }
  }
}
```

### Call `search_sa2_profiles` (`tools/call`)

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "method": "tools/call",
  "params": {
    "name": "search_sa2_profiles",
    "arguments": {
      "query": "remote heat stress diabetes burden low bulk billing",
      "top_k": 5
    }
  }
}
```

### Call `compare_regions` (`tools/call`)

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 5,
  "method": "tools/call",
  "params": {
    "name": "compare_regions",
    "arguments": {
      "region_a": "NT",
      "region_b": "ACT"
    }
  }
}
```

### Call `detect_equity_gaps` (`tools/call`)

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 6,
  "method": "tools/call",
  "params": {
    "name": "detect_equity_gaps",
    "arguments": {
      "metric": "avoidable_hospitalisations_per_100k",
      "z_threshold": 1.5
    }
  }
}
```

### Call `ask_health_agent` (`tools/call`)

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 7,
  "method": "tools/call",
  "params": {
    "name": "ask_health_agent",
    "arguments": {
      "question": "How do avoidable hospitalisations and GP visits compare between Major Cities and Very Remote SA2 areas?"
    }
  }
}
```

### Read a Resource (`resources/read`)

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 8,
  "method": "resources/read",
  "params": {
    "uri": "ahgd://schema/master_health_record"
  }
}
```

---

## 6. Supported Protocol Methods

- `initialize` — Negotiates MCP protocol version and server capabilities (`tools`, `resources`).
- `ping` — Lightweight liveness check returning `{}`.
- `tools/list` — Returns JSON Schema definitions for all 5 tools.
- `tools/call` — Executes a tool and returns structured MCP content blocks.
- `resources/list` — Lists available `ahgd://` resources.
- `resources/read` — Returns the JSON payload for the requested resource URI.

For architecture details and security guarantees, see [`docs/ai/ARCHITECTURE_V3.md`](./ARCHITECTURE_V3.md).
