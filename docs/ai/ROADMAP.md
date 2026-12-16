# AHGD Strategic Roadmap — Where Should We Take AHGD Next?

AHGD has progressed through three deliberate engineering generations:

- **V1:** Modular Python ETL for Australian SA2 health, demographic, and climate datasets.
- **V2:** Modern Data Stack pipeline (`Polars` + `DuckDB` + `dbt` + `Apache Airflow` + `Pydantic v2`).
- **V3 (Current):** Health Geography AI Engineering Layer (`Hybrid Lexical Retrieval (BM25 + TF-IDF Cosine RRF)` with optional `embed_fn`, `Defence-in-Depth Read-Only NL-to-SQL`, `Native Tool-Calling LLM Agent` with `Deterministic Offline Baseline`, `Active Small-Cell Redaction`, `MCP Server`, `Non-Circular Offline Evals`, and a `Zero-Build Vercel Public Explorer` running over a curated 60-SA2 illustrative sample dataset).

This roadmap answers **"Where should we take AHGD next?"**—charting four concrete phases to bridge the V2 ETL pipeline with deeper live-data, geospatial, and LLMOps engineering.

---

## Phase 1: Wire Live 2,473-SA2 DuckDB / MotherDuck Mart & Hosted Vercel Deployment

**Goal:** Replace the current 60-SA2 curated illustrative SQLite/JSON sample in `src/ai/` and `web/` with live, read-only analytical queries across all **2,473 Australian SA2 regions** produced by the V2 Airflow/dbt ETL pipeline.

### Key Deliverables
- **Live DuckDB / MotherDuck Backend:** Connect `src/ai/nl2sql.py` and root `api/ask.js` directly to the V2 `ahgd_etl_v2` Airflow/dbt output (`master_health_record`) via **MotherDuck** (or **DuckDB-Wasm** in-browser for zero-server cost), preserving read-only governance, query timeouts, and active small-cell redaction (`population_total < 100` -> `"[SUPPRESSED]"`).
- **Hosted Vercel Deployment:** Connect the repository to Vercel using [`vercel.json`](../../vercel.json), root `package.json` (`"type": "module"`), and root `api/ask.js`, enabling preview deployments per pull request and edge-cached static assets for `web/`.
- **Automated Eval & Dataset Refresh CI:** Add a GitHub Actions workflow running `python3 -m unittest discover -s tests/ai -v`, `node --test tests/web/test_web_engine.mjs`, and `python3 -m src.ai.export_web_data` on every pull request so evaluation scorecards and failure analyses stay continuously auditable.

### AI Engineering Signal
Demonstrates end-to-end ownership from raw ETL lakehouse to a live, publicly inspectable AI application with automated regression gates.

---

## Phase 2: Agentic Spatial Analytics & Dense + Sparse Hybrid Retrieval

**Goal:** Move beyond tabular SA2 filtering into **geospatial reasoning**—enabling the agent to answer proximity, catchment, and neighbourhood-clustering questions—and activate dense semantic embeddings alongside lexical retrieval.

### Key Deliverables
- **H3 Hexagonal Spatial Indexing & PostGIS Layer:** Index all 2,473 SA2 polygons alongside health facility locations (hospitals, GP clinics, Aboriginal Community Controlled Health Services) using Uber H3 cells and PostGIS spatial joins.
- **Spatial Toolset for `AHGDHealthAgent`:** Add `find_neighbouring_sa2s`, `compute_spatial_autocorrelation` (Moran's *I* for disease clusters), and `estimate_drive_time_catchment` tools exposed via both the agent and MCP server.
- **Pluggable Dense Embeddings (`embed_fn`):** Wire `HybridRetriever`'s existing `embed_fn` hook to domain-adapted dense embeddings (backed by `pgvector` or DuckDB `vss`) to improve Recall@k and MRR on paraphrased public-health queries while retaining the deterministic lexical RRF fallback for zero-network CI.

### AI Engineering Signal
Demonstrates practical hybrid retrieval engineering—quantifying dense+sparse gains against a strong BM25 + TF-IDF RRF baseline—paired with structured geospatial computation.

---

## Phase 3: LLMOps Observability, Red-Teaming & Fine-Tuned Health SQL Models

**Goal:** Harden the intelligence layer with structured telemetry, expanded adversarial security testing, and cost/latency benchmarking across hosted and local models.

### Key Deliverables
- **OpenTelemetry / Structured Trace Export:** Export `AgentTrace` spans (prompt safety latency, retrieval scores, SQL execution time, token usage, numeric grounding results) in OpenTelemetry format compatible with Langfuse, Arize Phoenix, or Honeycomb.
- **Expanded Red-Teaming Suite:** Extend `src/ai/evals.py` and `tests/ai/` with adversarial cases covering indirect prompt injection via data fields, cross-SA2 differencing attacks against small-cell suppression, and multi-turn jailbreak probing.
- **Fine-Tuned Small Language Model (SLM) for Australian Health SQL:** Curate an expert-verified `(question, schema, validated_sql)` dataset from AHGD's 2,473-SA2 schema and fine-tune a compact open-weights model (e.g. Qwen2.5-Coder / Llama-3.2 3B–8B via LoRA) served via `OLLAMA_BASE_URL`—benchmarking gold-SQL accuracy, numeric grounding, latency, and cost against frontier APIs in the non-circular eval harness.

### AI Engineering Signal
Directly demonstrates core senior AI engineering disciplines: evals-driven iteration, security red-teaming, observability, and empirical SLM vs. frontier-model trade-offs.

---

## Phase 4: Multi-Agent Policy Brief Pipeline & Public MCP Packaging

**Goal:** Expand AHGD from a single-turn analyst copilot into a verifiable **multi-agent public-health research workflow** and reusable MCP package.

### Key Deliverables
- **Multi-Agent Policy Brief Pipeline:** Orchestrate specialised roles—*Epidemiologist* (SQL & spatial trends), *Equity Auditor* (SEIFA & remoteness disparities), *Fact-Checker / Grounding Verifier* (strict numerical verification against DuckDB), and *Policy Writer*—to draft Australian health equity briefs with auditable inline citations.
- **Installable MCP Server Packaging:** Package `ahgd-mcp` with optional remote Streamable HTTP transport (in addition to `stdio`), allowing researchers and policymakers to attach live Australian SA2 health intelligence to any MCP-compatible assistant cleanly.
- **Open Australian Health Geography Eval Benchmark:** Publish the non-circular NL-to-SQL, retrieval, and equity-reasoning benchmark so external teams can evaluate foundation models on Australian geospatial public-health tasks.

### AI Engineering Signal
Positions AHGD as a transparent, well-tested reference architecture for trustworthy domain-specific AI in regulated public-sector settings.
