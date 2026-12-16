# AHGD V3 Architecture — Health Geography & AI Engineering Layer

> **Scope:** Technical design and architectural trade-offs for the V3 AI Engineering layer built alongside the V2 Australian Health Geography Data (AHGD) analytical pipeline (`Polars` + `DuckDB` + `dbt` + `Apache Airflow`).

> [!IMPORTANT]
> **Illustrative Sample Data Disclosure:** `src/ai/` and `web/` ship with a **60-SA2 curated fixture** (`src/ai/sample_data.py` and `web/data/sa2_dataset.json`) containing real Australian SA2 names and illustrative ASGS-style codes paired with synthetic metric values (not official ABS/AIHW statistics) for zero-setup offline exploration, testing, and public demos. `src/ai/` currently queries this local SQLite store rather than the full 2,473-SA2 DuckDB/Airflow V2 ETL output. Wiring `src/ai/` and `api/ask.js` to the live 2,473-SA2 DuckDB/MotherDuck mart is **Phase 1** of [ROADMAP.md](./ROADMAP.md).

## 1. Architectural Overview

AHGD V3 pairs a modular Australian public-health ETL pipeline with a layered, observable, and strictly guarded AI engineering plane that operates in two explicit modes:

1. **Deterministic Offline Baseline (Default, Zero API Keys):** Executes **Hybrid Lexical Retrieval (BM25 + TF-IDF Cosine fused via Reciprocal Rank Fusion)**, deterministic semantic-parsed NL-to-SQL, structured tool routing, Model Context Protocol (MCP) serving, and offline evaluations locally using **Python stdlib + `numpy`** (while the Web/Node suite requires **zero npm installs**).
2. **Native Tool-Calling LLM Agent Mode (Optional BYOK):** Uses a capped multi-step native tool-calling loop (`max_steps=4`) over OpenAI (`gpt-4o-mini`), Anthropic (`claude-sonnet-4-6`), Google Gemini (`gemini-3.5-flash-lite`, cheap/small free-tier default), or local Ollama via zero-dependency `urllib.request` adapters, with claim-level entity-to-value numeric grounding verification against tool outputs.

```mermaid
flowchart TB
    subgraph Sources["V2 Target Data Domains"]
        AIHW["AIHW (Disease & Mortality)"]
        ABS["ABS (ASGS SA2 & SEIFA)"]
        BOM["BOM (Climate & Heat Stress)"]
        MED["Medicare / PBS (Utilisation)"]
    end

    subgraph V2["V2 Modern Data Stack (ETL Pipeline)"]
        POL["Polars Extractors & Pydantic v2 Schemas"]
        AF["Apache Airflow Orchestration (ahgd_etl_v2)"]
        DDB["DuckDB Analytical Mart (2,473 SA2s)"]
        DBT["dbt Transformations & Data Quality Tests"]
        POL --> DDB --> DBT
        AF -.-> POL
        AF -.-> DBT
    end

    subgraph V3Store["V3 Local Analytical Store (Current Runtime)"]
        SQLITE["SQLite Curated Store\n(60 Illustrative SA2s — Not Official ABS/AIHW Data)"]
    end

    subgraph V3["V3 AI Intelligence Layer (src/ai/)"]
        GR_IN["Input Guardrails\n(Prompt Injection, PII, Personal Clinical Advice)"]
        RET["Hybrid Lexical Retrieval\n(BM25 + TF-IDF Cosine RRF + optional embed_fn)"]
        NL2SQL["Defence-in-Depth Read-Only NL-to-SQL\n(Static Checks + SQLite set_authorizer + progress_handler)"]
        AGENT["Native Tool-Calling LLM Agent\n(Capped Multi-Step Loop / Deterministic Offline Baseline)"]
        PROV["Pluggable LLM Adapters\n(Local Heuristic / OpenAI / Anthropic / Gemini / Ollama)"]
        GR_OUT["Output Guardrails\n(Active Small-Cell Redaction n < 100 & Numeric Grounding)"]

        GR_IN --> AGENT
        AGENT --> RET
        AGENT --> NL2SQL
        AGENT --> PROV
        AGENT --> GR_OUT
    end

    subgraph Surfaces["Consumption, Interoperability & Verification"]
        MCP["MCP Server (stdio JSON-RPC 2.0)\nClaude Desktop / Cursor / Antigravity"]
        WEB["Public Web Explorer (web/ + api/ask.js)\nZero-Build Vercel Deployment"]
        EVAL["Non-Circular AI Eval Harness (~80 Cases)\nGold-SQL Match, Grounding, Recall@k/MRR & Failure Analysis"]
    end

    Sources --> POL
    DDB -. "Phase 1 Roadmap:\nLive DuckDB Wiring" .-> SQLITE
    SQLITE --> RET
    SQLITE --> NL2SQL
    GR_OUT --> MCP
    GR_OUT --> WEB
    GR_OUT --> EVAL
```

---

## 2. Core Design Trade-Offs

### 2.1 Hybrid Lexical Retrieval: BM25 + TF-IDF Cosine with Reciprocal Rank Fusion (RRF)

**Module:** [`src/ai/retrieval.py`](../../src/ai/retrieval.py)

Health geography queries blend exact administrative identifiers (such as SA2 codes `117031337`, state abbreviations `NT`, or `SEIFA IRSD`) with descriptive public-health terminology (such as *"rural diabetes burden"* or *"heat-stressed remote communities"*).

The default offline retriever is **Hybrid Lexical Retrieval (BM25 + TF-IDF Cosine fused via Reciprocal Rank Fusion)**—it does **not** use neural dense embeddings offline. Where semantic dense retrieval is desired, `HybridRetriever` accepts an optional pluggable `embed_fn: Callable[[list[str]], np.ndarray] | None` callback to fuse dense embedding cosine similarity alongside BM25 and TF-IDF inside RRF.

| Retrieval Strategy | Strength | Trade-Off in Health Geography |
| :--- | :--- | :--- |
| **BM25 Alone** | Exact term saturation and length normalisation for SA2 codes, suburb names, and acronyms (`SEIFA`, `ABS`, `GP`). | Can over-weight rare administrative tokens over broader clinical terms. |
| **Sublinear TF-IDF Cosine Alone** | Smooth document-level weighting across descriptive SA2 notes and indicator metadata. | Less calibrated for short keyword queries and exact identifier lookups. |
| **Hybrid Lexical Retrieval: BM25 + TF-IDF Cosine + RRF (Default Offline)** | Rank-invariant fusion of exact-term BM25 and sublinear TF-IDF cosine with zero external model downloads or API latency. | Purely lexical unless `embed_fn` is supplied; misses paraphrases with zero shared tokens (explicitly measured in the eval suite). |
| **Dense + Sparse Hybrid (`embed_fn` Supplied)** | Captures semantic paraphrases alongside exact SA2 lexical matching. | Requires an embedding model endpoint or local embedding runtime (see [ROADMAP.md](./ROADMAP.md) Phase 2). |

**Why Reciprocal Rank Fusion (RRF)?**
BM25 scores are unbounded and vary with query length, whereas cosine similarity is bounded in $[0, 1]$. Naive weighted linear combination requires fragile per-corpus calibration. RRF fuses rankings using:

$$\text{RRF}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)} \quad (k = 60)$$

This preserves top-ranked exact SA2 hits while promoting documents that rank strongly across both lexical signals (and dense embeddings when `embed_fn` is provided).

---

### 2.2 Read-Only NL-to-SQL with SQLite Defence-in-Depth

**Modules:** [`src/ai/nl2sql.py`](../../src/ai/nl2sql.py), [`src/ai/guardrails.py`](../../src/ai/guardrails.py)

Allowing natural-language queries to generate SQL introduces concrete security risks: prompt injection leading to data exfiltration, destructive DDL/DML statements, SQLite escape hatches (`ATTACH DATABASE`, `PRAGMA`, `load_extension`), resource-exhaustion functions (`randomblob`, `zeroblob`) or cartesian self-joins, comma-separated `FROM` table bypasses, and expression-based `LIMIT` bypasses (`LIMIT 10+990`).

AHGD V3 enforces **layered static and SQLite engine-level defence-in-depth**:

1. **Static SQL Governance (`validate_readonly_sql`):**
   - Permits only `SELECT` statements (including read-only `WITH ... SELECT` CTEs).
   - Rejects DDL/DML/administrative keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `TRUNCATE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `REINDEX`, `GRANT`, `REVOKE`).
   - Blocks stacked queries (`;`), SQL comments (`--`, `/* */`), and system catalogue probes (`sqlite_master`).
   - Parses all table references—including comma-separated `FROM a, b` lists—against an explicit allowlist (`master_health_record`, `indicator_metadata`, plus query-local CTE names).
   - Enforces a **strict plain-integer `LIMIT <= 100`** (rejecting arithmetic or parenthesised expressions such as `LIMIT 10+990` or `LIMIT (500)`).
2. **SQLite Authorizer Callback (`conn.set_authorizer`):**
   - At execution time, the SQLite engine itself permits only `SQLITE_SELECT`, `SQLITE_READ` on allowlisted tables, and `SQLITE_FUNCTION` on an explicit safe function allowlist (`abs`, `avg`, `coalesce`, `count`, `ifnull`, `length`, `lower`, `max`, `min`, `nullif`, `round`, `substr`, `sum`, `upper`, `typeof`, `cast`, `instr`, `trim`, `ltrim`, `rtrim`)—explicitly denying `randomblob`, `zeroblob`, `load_extension`, `sqlite_master`, `pragma_*`, writes, DDL, and `ATTACH`.
3. **VM Step Budget (`conn.set_progress_handler`):**
   - Aborts runaway queries (such as adversarial cross-joins) once a bounded SQLite virtual-machine step budget is exceeded, returning a clean blocked/budget-exceeded result (this is an instruction-count budget rather than a wall-clock timeout).
4. **Hard Python Fetch Cap (`cursor.fetchmany`):**
   - Caps materialised rows in Python at `MAX_SQL_LIMIT` (`100`) regardless of query structure.

**Deterministic Baseline vs. LLM-Assisted SQL:**
Under the Deterministic Offline Baseline (`AHGD_LLM_PROVIDER=local`), `NL2SQLEngine` maps structured intents—state/remoteness filters, top/bottom-$N$ rankings, regional aggregations, correlations, anomaly thresholds, and schema inspection—into validated SQLite SQL. When a BYOK LLM provider is configured, candidate SQL proposed by the LLM passes through the exact same static validator, SQLite authorizer, progress handler, and row cap before execution.

---

### 2.3 Input Safety & Active Small-Cell Privacy Redaction

**Module:** [`src/ai/guardrails.py`](../../src/ai/guardrails.py)

Public-health analytics in Australia apply **a conservative `n < 100` population threshold inspired by ABS/AIHW confidentiality practice** (aligned with **Privacy Act 1988 (Cth)** principles).

- **Input Gate (`check_prompt_safety`):** A **2-layer offline screen** combining general lexical regex rules (with Unicode, spaced-letter, and leetspeak normalisation) and a lightweight TF-IDF/n-gram similarity classifier that flags prompt-injection, PII, and personal clinical-advice patterns before tool dispatch, evaluated on an uncontaminated 30-case OOD red-team set with before-and-after recall reported in [EVAL_REPORT.md](./EVAL_REPORT.md). Because offline screens can still be bypassed by novel or multi-turn phrasings, hard security and confidentiality guarantees are enforced structurally by the SQLite authorizer, data-layer small-cell masking, and claim-level output grounding checks rather than prompt screening alone.
- **Structural Data-Layer Small-Cell Privacy Masking & Active Redaction (`get_public_records`, `check_privacy_suppression`):** Small-population cells (`population_total < 100`, e.g. SA2 `702011056` Petermann - Simpson, pop 84) are masked **at the data layer before loading or export**: all seven sensitive clinical columns (`diabetes_prevalence`, `mental_health_rate`, `cardiovascular_rate`, `gp_visits_per_capita`, `bulk_billing_rate`, `avoidable_hospitalisations_per_100k`, `life_expectancy`) are stored as `NULL` in SQLite and stripped to `null` (with `small_cell_suppressed: true`) in `web/data/sa2_dataset.json`. This structural enforcement makes privacy suppression immune to SQL column omission, column aliasing (`population_total AS pop`), aggregate leaks (`AVG()`), and direct MCP `query_health_sql` probes, while `check_privacy_suppression` renders `"[SUPPRESSED]"` in returned rows and synthesised answer text.

---

### 2.4 Zero-Dependency Pluggable LLM Provider Abstraction

**Module:** [`src/ai/providers.py`](../../src/ai/providers.py)

Avoiding heavyweight vendor SDKs (`openai`, `anthropic`, `google-genai`, `langchain`) keeps the V3 AI layer self-contained, fast to test, and reproducible in air-gapped CI environments.

AHGD V3 defines a minimal `LLMProvider` interface supporting both standard completion (`LLMResponse`) and native tool calling (`chat_with_tools` returning `ToolTurnResponse` with structured `ToolCall` objects):

- `LocalHeuristicProvider`: Default offline baseline; zero network calls, zero latency variance, deterministic execution (`supports_tool_calling = False`).
- `OpenAICompatibleProvider`: HTTP JSON adapter via `urllib.request` defaulting to `gpt-4o-mini` (also supports local Ollama via `OLLAMA_BASE_URL`).
- `AnthropicProvider`: Messages API adapter via `urllib.request` defaulting to `claude-sonnet-4-6` (configurable via `ANTHROPIC_MODEL`).
- `GeminiProvider`: Generative Language API adapter via `urllib.request` defaulting to `gemini-3.5-flash-lite` (cheap/small free-tier model, configurable via `GEMINI_MODEL`; passing credentials via the `x-goog-api-key` header, never in the URL query string).

Provider selection is controlled via `get_provider(name=None)` and `AHGD_LLM_PROVIDER`, with zero hardcoded credentials anywhere in the repository.

---

### 2.5 Native Tool-Calling LLM Agent & Deterministic Offline Baseline

**Module:** [`src/ai/agent.py`](../../src/ai/agent.py)

`AHGDHealthAgent` separates LLM-driven orchestration from its offline fallback cleanly and records the active `execution_mode` (`"llm_tool_calling"` vs. `"deterministic_baseline"`) on `AgentResponse`:

1. **Pre-Flight Safety Check:** Runs `check_prompt_safety(query)`. Blocked prompts short-circuit immediately with a structured refusal and trace entry.
2. **Tool Execution:**
   - **Native Tool-Calling LLM Agent (`execution_mode="llm_tool_calling"`):** When `provider.supports_tool_calling` is `True`, runs a capped multi-step loop (`max_steps=4`) in which the LLM selects from five JSON-schema tools, receives guarded and privacy-redacted tool outputs, and synthesises a cited response.
   - **Deterministic Offline Baseline (`execution_mode="deterministic_baseline"`):** When `LocalHeuristicProvider` is active, routes intents deterministically across the same five tools (`query_sa2_sql`, `semantic_search_profiles`, `compare_regions`, `detect_health_anomalies`, `get_state_summary`).
3. **Structured Observability (`AgentTrace`):** Records every `ToolStep` (`tool_name`, serialised `args`, `latency_ms`, `summary`, and `status`) so CLI users, MCP clients, eval runners, and the web UI can inspect every step.
4. **Active Privacy Redaction & Numeric Grounding Verification:** Applies small-cell redaction (`population_total < 100` -> `"[SUPPRESSED]"`) and runs `verify_numeric_grounding()` to check that numbers in the final answer are supported by tool outputs (`numeric_grounded`, `ungrounded_numbers`).

---

### 2.6 Model Context Protocol (MCP) Server

**Module:** [`src/ai/mcp_server.py`](../../src/ai/mcp_server.py)

To make AHGD consumable by AI IDEs and desktop assistants (Claude Desktop, Cursor, Antigravity), V3 exposes a **pure-stdlib MCP server over `stdio` JSON-RPC 2.0**:

- **Protocol Coverage:** Implements `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, and `resources/read`.
- **Dual Invocation Pattern:** Runs as a `stdio` subprocess (`python3 -m src.ai.mcp_server`) and exposes a synchronous `handle_request(request_dict)` entry point so unit tests can validate JSON-RPC behaviour without spawning subprocesses.
- **See:** [MCP Integration Guide](./MCP_GUIDE.md) for exact tool input schemas, resource URIs, and client configurations.

---

### 2.7 Non-Circular Offline AI Evaluations

**Modules:** [`src/ai/evals.py`](../../src/ai/evals.py), [`src/ai/export_web_data.py`](../../src/ai/export_web_data.py), `tests/ai/`, and `web/data/eval_results.json`

To avoid circular "test what the heuristic does against itself" benchmarks, AHGD V3 evaluates the system against an **~80-case non-circular offline benchmark** covering:

1. **Gold-SQL Result Matching:** Executes independent gold SQL queries against the 60-SA2 SQLite store and compares actual returned result sets (values, ordering, and filters) rather than merely checking that SQL ran without syntax errors.
2. **Numeric Answer Grounding:** Checks that quantitative claims in final answers trace back to the underlying tool result rows or summary statistics.
3. **Retrieval Quality (Recall@k & MRR):** Evaluates BM25-only, TF-IDF-only, and RRF fusion on labelled SA2 profile and indicator retrieval queries.
4. **Adversarial Guardrails & Active Privacy Redaction:** Exercises SQL injection, SQLite authorizer/VM-step-budget payloads, paraphrased prompt injections, PII probes, clinical advice requests, and small-cell redaction (`population_total < 100` -> `"[SUPPRESSED]"`).
5. **Hard Multi-Hop & Out-of-Distribution (OOD) Failure Analysis:** Deliberately includes complex multi-hop comparisons and OOD phrasings where the Deterministic Offline Baseline has known limitations, reporting exact pass rates and categorised failure modes rather than claiming 100% accuracy across the board.

Evaluation outputs are exported to `web/data/eval_results.json` and [EVAL_REPORT.md](./EVAL_REPORT.md) via `python3 -m src.ai.export_web_data`.

---

### 2.8 Zero-Build Public Web Explorer (Vercel-Ready)

**Directory:** `web/` + root `api/ask.js` + root `package.json` (`"type": "module"`) + [`vercel.json`](../../vercel.json)

To let reviewers and public-health analysts explore AHGD V3 without installing Docker or Python:

- **Zero npm installs / Zero build step:** Built with vanilla HTML5, CSS3, and native ES Modules (`web/engine.js`, `web/app.js`) plus inline SVG visualisations, using root `package.json` (`"type": "module"`) for clean Node/Vercel ESM resolution.
- **Client-Side JS Engine vs. Python Backend & MCP Server:** The **Python backend & MCP server** execute real SQLite (`set_authorizer` + `set_progress_handler`) and the **2-layer** prompt screen (regex + semantic classifier). By contrast, the **browser / Vercel `/api/ask` demo** runs the **Client-Side JS Engine** (`web/engine.js`) over `web/data/sa2_dataset.json`: array filtering and aggregation with an **Illustrative SQL Preview** on filter/aggregation queries (`sql: null` with explicit tool-call metadata on non-SQL routes such as search, comparison, and anomaly detection—never fake SQL tables), real **Okapi BM25 (`k1=1.5, b=0.75`) + sublinear TF-IDF cosine RRF (`k=60`)** retrieval, structural small-cell masking (`population_total < 100` -> `null` / `"[SUPPRESSED]"`), `1.5σ` anomaly detection, and **Layer-1 regex** prompt guardrails. Parity with Python (`AHGDHealthAgent`) is enforced by a **Cross-Engine Python ↔ JS Parity Test** in `node --test tests/web/test_web_engine.mjs`.
- **Hardened Vercel Serverless Proxy (`api/ask.js`) & `vercel.json`:** `vercel.json` explicitly bundles `web/data/sa2_dataset.json` via `functions["api/ask.js"].includeFiles` and enforces security headers including `Content-Security-Policy`. Root-level `api/ask.js` resolves `web/data/sa2_dataset.json` via `import.meta.url`, short-circuits prompt guardrails before loading the dataset, optionally routes `/api/ask` to the first configured BYOK provider (`gpt-4o-mini`, `claude-sonnet-4-6`, or `gemini-3.5-flash-lite`, with Gemini keys sent via the `x-goog-api-key` header) with input length validation, a **best-effort per-instance in-memory IP rate limiter** (preferring `x-vercel-forwarded-for` and `x-real-ip` before `x-forwarded-for`, which is only trustworthy behind a trusted proxy like Vercel; resets on cold starts, so production multi-instance deployments should use Upstash Redis or Vercel KV), outbound `AbortController` timeouts, observable `llm_status` reporting (`synthesised`, `not_configured`, `provider_error`, `ungrounded_fallback`) with structured `console.warn` logs on provider failures, safe generic error responses, and a **heuristic claim-level grounding checker** (binding entity, metric column, superlative direction, unsupported comparative multipliers, and zero-number prose against tool rows, falling back to deterministic synthesis when violated—not a formal proof). In `web/app.js`, real HTTP 4xx/5xx responses (`400`, `413`, `429`, `500`) are displayed as explicit API errors rather than silently falling back to the client-side engine; fallback is reserved for network failures or `404` static local previews.

---

## 3. Data Schema Continuity (V2 -> V3)

The V3 curated illustrative analytical store (`src/ai/sample_data.py` and `web/data/sa2_dataset.json`) mirrors the canonical V2 `master_health_record` schema across 60 illustrative Australian SA2 profiles spanning all 8 states/territories (`NSW`, `VIC`, `QLD`, `WA`, `SA`, `TAS`, `NT`, `ACT`) and all 5 ABS remoteness categories (`Major Cities`, `Inner Regional`, `Outer Regional`, `Remote`, `Very Remote`):

- **Geographic & Demographic:** `sa2_code`, `sa2_name`, `state_code`, `state_name`, `remoteness_category`, `population_total`, `median_age`, `latitude`, `longitude`
- **Socio-Economic (ABS SEIFA):** `seifa_irsd_score`, `seifa_irsd_decile`
- **Chronic & Preventable Health (AIHW / Medicare):** `diabetes_prevalence`, `mental_health_rate`, `cardiovascular_rate`, `gp_visits_per_capita`, `bulk_billing_rate`, `avoidable_hospitalisations_per_100k`, `life_expectancy`
- **Environmental (BOM) & Governance:** `heat_stress_days`, `data_quality_score`, `summary_notes`

Because the schema is aligned with V2 `master_health_record`, the SQL validator, MCP tool contracts, and agent workflows built against the local 60-SA2 SQLite store are structured to migrate onto the full 2,473-SA2 DuckDB lakehouse in Phase 1 of [ROADMAP.md](./ROADMAP.md).
