# Australian Health Geography Data (AHGD)

AHGD pairs an Australian public-health ETL pipeline (Polars, DuckDB, dbt, Apache Airflow) with a local AI query layer, a stdio MCP server, and a zero-build web explorer. The Web/Node explorer and tests require **zero npm installs** (pure Node ESM + vanilla HTML/CSS/JS), while the Python AI/MCP suite runs offline using **Python stdlib + `numpy`** with zero API keys—and optional BYOK support for OpenAI, Anthropic, Google Gemini, or Ollama.

> [!IMPORTANT]
> **Illustrative synthetic dataset (60 SA2s):** `src/ai/` and `web/` ship with a 60-SA2 fixture (`src/ai/sample_data.py` and `web/data/sa2_dataset.json`) containing real Australian SA2 names and illustrative ASGS-style codes paired with synthetic metric values (not official ABS/AIHW statistics). It runs on a local SQLite store rather than the full 2,473-SA2 DuckDB V2 ETL output; wiring the AI layer to the live DuckDB mart is Phase 1 of [docs/ai/ROADMAP.md](./docs/ai/ROADMAP.md).

## What Is Verified vs. Not Yet Run

| Area | Status | Notes |
| :--- | :--- | :--- |
| Local SQLite NL-to-SQL & safety controls | Verified locally | Read-only SQL checks, SQLite `set_authorizer`, VM step budget, `LIMIT <= 100`, Python fetch cap |
| Prompt guardrails (OOD red-team recall) | Measured (30-case OOD set) | **10.0%** OOD red-team recall (0.00% benign OOD false-positive rate); in-distribution sanity checks are reported separately in [EVAL_REPORT.md](./docs/ai/EVAL_REPORT.md) |
| Structural small-cell confidentiality masking | Verified locally | A conservative `n < 100` population threshold inspired by ABS/AIHW confidentiality practice (aligned with Privacy Act 1988 principles); `population_total < 100` masked to `NULL`/`null` at the data layer and rendered as `[SUPPRESSED]` |
| MCP server (`stdio` JSON-RPC 2.0) | Verified locally | `initialize`, `tools/list`, `tools/call`, `resources/list`, `resources/read` tested via `tests/ai/` |
| Python ↔ JS engine parity | Verified locally | 14 identical prompts verified across `src/ai/agent.py` and `web/engine.js` via `node --test` |
| Mock-LLM tool calling & grounding fallback | Verified locally | Tested with mocked OpenAI/Anthropic/Gemini responses in Python and Node (`api/ask.js`) |
| Live hosted LLM eval (`gemini-3.5-flash-lite`) | Measured (24-case slice) | Hard multi-hop queries: **5/7 (71.4%) rows correct**, **3/7 (42.9%) pass without fallback** (vs **0/7** deterministic baseline); overall 24-case slice: **16/24 (66.7%) rows correct**, **12/21 (57.1%) LLM prose grounded**, **10/24 (41.7%) pass without fallback** (vs **17/24** deterministic baseline); **42.9%** grounding-fallback rate, **4.81 s** P50 / **28.19 s** P95 latency, **100,325** tokens (~$0.0096 illustrative reference rate); see [EVAL_REPORT.md](./docs/ai/EVAL_REPORT.md) & [live_llm_eval.json](./web/data/live_llm_eval.json) |
| Live Vercel cloud deployment | Not yet run | `vercel.json` and `api/ask.js` are verified locally via Node tests, not deployed to Vercel |
| Full 2,473-SA2 DuckDB/Airflow integration | Not yet wired | V2 ETL runs separately via Docker/Airflow; `src/ai/` currently queries the 60-SA2 SQLite fixture |

### Known Limits

- **Serverless latency budget:** Live multi-turn tool-calling P95 latency (`28.2 s`) exceeds Vercel's `maxDuration: 15 s` and `api/ask.js`'s `6 s` upstream timeout, so `/api/ask` intentionally runs single-turn BYOK prose synthesis over the Client-Side JS Engine rather than multi-turn tool calling.
- **Grounding checker scope:** The claim-level grounding checker verifies numeric and entity claims against tool output only; it does not verify causal or qualitative prose claims.

## Architecture

```mermaid
flowchart LR
    subgraph V2["V2 ETL Pipeline (Separate Docker/Airflow Stack)"]
        SRC["ABS / AIHW / BOM / Medicare"]
        POL["Polars & Pydantic v2"]
        DBT["dbt Models & Tests"]
        DDB["DuckDB Mart (2,473 SA2s)"]
        SRC --> POL --> DBT --> DDB
    end

    subgraph V3["V3 Python AI Layer (src/ai/ — Local SQLite Runtime)"]
        SQLITE["SQLite Fixture (60 Synthetic SA2s)"]
        GRD["Prompt Heuristic Screen &\nStructural n < 100 Masking"]
        AGT["AHGDHealthAgent\n(Multi-Turn Tool-Calling LLM\nor Offline Baseline)"]
        RET["Lexical Retrieval\n(BM25 + TF-IDF RRF)"]
        SQL["Read-Only NL-to-SQL\n(SQLite Authorizer + VM Step Budget)"]
        GRD --> AGT
        AGT --> RET
        AGT --> SQL
        SQLITE --> RET
        SQLITE --> SQL
    end

    subgraph WebDemo["Web Explorer & Serverless Demo (web/ + api/ask.js)"]
        JSON["Exported Fixture\n(web/data/sa2_dataset.json)"]
        WEB["Client-Side JS Engine\n(Array Filter + BM25/TF-IDF RRF\n+ Optional Single-Turn BYOK Synthesis,\nNo Tool Calling)"]
        JSON --> WEB
    end

    subgraph Surfaces["Python Interfaces & Checks"]
        MCP["MCP Server (stdio)"]
        EVL["Offline & Live Evals (src/ai/evals.py)"]
    end

    DDB -. "Phase 1 Roadmap" .-> SQLITE
    SQLITE -. "export_web_data.py" .-> JSON
    AGT --> MCP
    AGT --> EVL
```

See [docs/ai/ARCHITECTURE_V3.md](./docs/ai/ARCHITECTURE_V3.md) for detailed design trade-offs.

## Local Quick Start

The Web/Node suite requires **zero npm installs** and no build step; the Python AI/MCP suite runs offline on **Python stdlib + `numpy`** with no API key required.

```bash
# 1. Preview the web explorer locally (open http://localhost:8000)
python3 -m http.server 8000 --directory web

# 2. Run the Python AI, security, MCP, and eval test suite
python3 -m unittest discover -s tests/ai -v

# 3. Run the Node web engine, /api/ask handler, and Python <-> JS parity tests
node --test tests/web/test_web_engine.mjs
```

### Other useful local commands

```bash
# Run a single query against the offline agent
python3 -c "from src.ai.agent import AHGDHealthAgent; print(AHGDHealthAgent().ask('Top 5 SA2 regions with the highest diabetes prevalence').answer)"

# Test the stdio MCP server handshake
printf '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}\n' | python3 -m src.ai.mcp_server

# Regenerate web/data/sa2_dataset.json, web/data/eval_results.json, and docs/ai/EVAL_REPORT.md
python3 -m src.ai.export_web_data
```

### Optional BYOK LLM configuration

Copy `.env.example` to `.env` and set `AHGD_LLM_PROVIDER` (`openai`, `anthropic`, `gemini`, or `ollama`) with the matching API key or `OLLAMA_BASE_URL` (`GEMINI_MODEL` defaults to the cheap/small free-tier `gemini-3.5-flash-lite`). Without a key, the app uses the offline deterministic baseline.

## How the V3 Components Work

- **Read-only NL-to-SQL (`src/ai/nl2sql.py`, `src/ai/guardrails.py`):** In the Python backend and MCP server, queries execute against real SQLite restricted to `SELECT`/`WITH` on allowlisted tables with plain-integer `LIMIT <= 100`, a `set_authorizer` safe-function allowlist, a `set_progress_handler` VM step budget, and a Python `fetchmany` cap.
- **Prompt guardrails (`src/ai/guardrails.py`, `web/engine.js`):** The Python backend and MCP server run a 2-layer offline screen (normalised regex plus TF-IDF similarity), achieving **10.0% OOD red-team recall** (0.00% benign OOD false-positive rate on the 30-case held-out OOD set in [docs/ai/EVAL_REPORT.md](./docs/ai/EVAL_REPORT.md)), while the browser and `/api/ask` demo run Layer-1 regex guardrails backed structurally by the SQLite authorizer, small-cell masking, and numeric/entity grounding checks.
- **Small-cell confidentiality masking (`src/ai/sample_data.py`):** Using a conservative `n < 100` population threshold inspired by ABS/AIHW confidentiality practice (aligned with Privacy Act 1988 principles), all 7 clinical fields for small-population SA2s are stored as `NULL`/`null` before loading or export and rendered as `[SUPPRESSED]` so SQL aliasing or `AVG()` cannot leak them.
- **Lexical retrieval (`src/ai/retrieval.py`, `web/engine.js`):** Both Python and the Client-Side JS Engine fuse Okapi BM25 (`k1=1.5, b=0.75`) and sublinear TF-IDF cosine similarity via Reciprocal Rank Fusion (RRF, `k=60`), with an optional Python `embed_fn` hook for external embeddings.
- **Public web explorer (`web/`, `api/ask.js`):** Vanilla HTML/CSS/ESM (**zero npm installs**) runs the Client-Side JS Engine (array filtering with illustrative SQL previews, `sql: null` on non-SQL routes, real BM25+TF-IDF RRF, and on-chart synthetic-data watermarks), while `/api/ask` adds input validation, per-instance IP rate limiting, optional BYOK synthesis (`gemini-3.5-flash-lite` default for Gemini) with observable `llm_status` badges, and heuristic claim-level grounding fallback.
- **Offline evals (`src/ai/evals.py`):** Benchmarks gold-SQL result matching, entity-to-value grounding, retrieval Recall@k/MRR, held-out guardrail precision/recall, and hard multi-hop/OOD cases, exporting results to [docs/ai/EVAL_REPORT.md](./docs/ai/EVAL_REPORT.md) and `web/data/eval_results.json`.

## V2 ETL Pipeline (Docker / Airflow)

The V2 ETL stack (Polars, DuckDB, dbt, Airflow `ahgd_etl_v2`) runs via Docker Compose:

```bash
docker-compose build
docker-compose up -d
# Open http://localhost:8080, unpause ahgd_etl_v2, and trigger a run
```

See [docs/technical/ETL_PROCESS_DOCUMENTATION.md](./docs/technical/ETL_PROCESS_DOCUMENTATION.md) and [docs/data_dictionary/data_dictionary.md](./docs/data_dictionary/data_dictionary.md) for schema and pipeline details.

## Project Structure

```text
ahgd/
├── api/ask.js              # Vercel serverless proxy (validation, rate limit, grounding fallback)
├── src/ai/                 # V3 AI layer (agent, nl2sql, retrieval, guardrails, mcp_server, evals)
├── src/{extractors,transformers,validators,loaders,pipelines,api,cli}/  # V2 ETL modules
├── web/                    # Zero-build static explorer (index.html, styles.css, engine.js, app.js, data/)
├── tests/ai/               # Python unittest suite for V3 AI, privacy, MCP, and evals
├── tests/web/              # Node built-in tests for web/engine.js, web/app.js, api/ask.js, and parity
├── docs/ai/                # ARCHITECTURE_V3.md, MCP_GUIDE.md, EVAL_REPORT.md, ROADMAP.md
├── ahgd_dbt/ & dags/       # V2 dbt models and Airflow DAGs
├── package.json            # Minimal ESM config (zero npm dependencies)
└── vercel.json             # Vercel static output, includeFiles, and CSP headers
```

## Documentation & Security

- [V3 Architecture & Trade-Offs](./docs/ai/ARCHITECTURE_V3.md)
- [MCP Server Guide](./docs/ai/MCP_GUIDE.md)
- [Evaluation Report](./docs/ai/EVAL_REPORT.md)
- [Strategic Roadmap](./docs/ai/ROADMAP.md)
- [Data Dictionary](./docs/data_dictionary/data_dictionary.md) · [Data Analyst Tutorial](./docs/DATA_ANALYST_TUTORIAL.md)
- [Security Policy](./SECURITY.md) · [Security Guidelines](./docs/security/SECURITY_GUIDELINES.md)

Please do not open public GitHub issues for security vulnerabilities; see [SECURITY.md](./SECURITY.md).
