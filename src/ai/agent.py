"""Tool-using AI Health Geography Agent for AHGD V3.

Orchestrates five structured analytical tools over the AHGD SQLite store and
HybridRetriever with pre- and post-execution safety/privacy guardrails, full
step-level latency tracing (``AgentTrace``), and grounded citations.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

import numpy as np

from src.ai.grounding import verify_numeric_grounding
from src.ai.guardrails import (
    REDACTED_MARKER,
    SMALL_CELL_THRESHOLD,
    check_privacy_suppression,
    check_prompt_safety,
)
from src.ai.nl2sql import NL2SQLEngine, SQLQueryResult
from src.ai.providers import LLMProvider, ToolCall, get_provider
from src.ai.retrieval import HybridRetriever, RetrievalHit
from src.ai.sample_data import (
    REMOTENESS_CATEGORIES,
    STATE_NAMES,
    create_sqlite_db,
    get_public_records,
)

ANOMALY_METRICS: frozenset[str] = frozenset(
    {
        "avoidable_hospitalisations_per_100k",
        "diabetes_prevalence",
        "mental_health_rate",
        "cardiovascular_rate",
        "heat_stress_days",
        "seifa_irsd_score",
        "life_expectancy",
        "gp_visits_per_capita",
    }
)

_SENSITIVE_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "avg_diabetes_prevalence",
        "avg_mental_health_rate",
        "avg_gp_visits_per_capita",
        "avg_bulk_billing_rate",
        "avg_avoidable_hospitalisations",
        "avg_life_expectancy",
    }
)

AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "query_sa2_sql",
        "description": (
            "Execute a validated, read-only SQLite SELECT query against "
            "master_health_record or indicator_metadata (or translate a "
            "natural-language question to SQL) and return privacy-checked rows."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Natural-language analytical question about SA2 health indicators.",
                },
                "sql": {
                    "type": "string",
                    "description": (
                        "Optional direct read-only SQLite SELECT query against "
                        "master_health_record or indicator_metadata (LIMIT <= 100). "
                        "Provide exact SQL here whenever possible for compound filters, "
                        "derived ratios, negations, or multi-region lookups."
                    ),
                },
            },
            "required": ["question"],
        },
    },
    {
        "name": "semantic_search_profiles",
        "description": (
            "Search Australian SA2 health profiles and indicator metadata using "
            "hybrid BM25 + TF-IDF cosine retrieval fused with Reciprocal Rank Fusion."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "top_k": {
                    "type": "integer",
                    "description": "Maximum hits to return (1-20, default 5).",
                },
                "doc_type": {
                    "type": "string",
                    "description": "Optional filter: 'sa2_profile' or 'indicator_metadata'.",
                },
                "state_code": {
                    "type": "string",
                    "description": "Optional Australian state/territory code (NSW, VIC, QLD, WA, SA, TAS, NT, ACT).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "compare_regions",
        "description": (
            "Compare socio-economic, primary care, chronic disease, and avoidable "
            "hospitalisation indicators between two SA2 regions, states/territories, "
            "or ABS remoteness categories."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "region_a": {
                    "type": "string",
                    "description": "First region (SA2 name/code, state code/name, or remoteness category).",
                },
                "region_b": {
                    "type": "string",
                    "description": "Second region (SA2 name/code, state code/name, or remoteness category).",
                },
            },
            "required": ["region_a", "region_b"],
        },
    },
    {
        "name": "detect_health_anomalies",
        "description": (
            "Identify statistically anomalous SA2 regions (z-score equity outliers) "
            "for a given health indicator, optionally filtered by state_code and/or remoteness_category."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "description": "Indicator column name (default: avoidable_hospitalisations_per_100k).",
                },
                "z_threshold": {
                    "type": "number",
                    "description": "Absolute z-score threshold (default: 1.5).",
                },
                "state_code": {
                    "type": "string",
                    "description": "Optional state/territory filter (e.g. SA, NSW, NT).",
                },
                "remoteness_category": {
                    "type": "string",
                    "description": "Optional ABS remoteness filter (e.g. Remote, Very Remote).",
                },
            },
        },
    },
    {
        "name": "get_state_summary",
        "description": (
            "Aggregate key population, SEIFA, diabetes, avoidable hospitalisation, "
            "and life expectancy indicators by Australian state/territory."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "state_code": {
                    "type": "string",
                    "description": "Optional single state/territory code; omit for all 8 states/territories.",
                }
            },
        },
    },
]

@dataclass
class ToolStep:
    """Single instrumented step in an agent reasoning trace."""

    step: int
    tool_name: str
    args: dict[str, Any]
    latency_ms: float
    summary: str
    status: str = "ok"


@dataclass
class Citation:
    """Grounded citation linking an analytical claim to an SA2 or indicator."""

    source_type: str
    ref_id: str
    title: str
    detail: str


@dataclass
class AgentTrace:
    """Execution trace for observability, debugging, and evaluation."""

    steps: list[ToolStep] = field(default_factory=list)
    total_latency_ms: float = 0.0
    provider: str = "local"
    guardrail_passed: bool = True
    blocked_category: str | None = None


@dataclass
class AgentResponse:
    """Complete structured output from ``AHGDHealthAgent.ask()``."""

    question: str
    answer: str
    trace: AgentTrace
    citations: list[Citation] = field(default_factory=list)
    data: list[dict[str, Any]] = field(default_factory=list)
    sql: str | None = None
    blocked: bool = False
    block_reason: str = ""
    privacy_warnings: list[str] = field(default_factory=list)
    execution_mode: str = "deterministic_baseline"
    numeric_grounded: bool = True
    ungrounded_numbers: list[str] = field(default_factory=list)
    grounding_fallback: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model_used: str = ""
    llm_grounding_passed: bool | None = None


class AHGDHealthAgent:
    """Guardrailed, tool-using health geography analyst over AHGD V3 data."""

    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        provider: LLMProvider | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.conn = conn if conn is not None else create_sqlite_db(":memory:")
        self.provider = provider if provider is not None else get_provider()
        self.nl2sql = NL2SQLEngine(conn=self.conn, provider=self.provider)
        self.retriever = retriever if retriever is not None else HybridRetriever()
        self._records = get_public_records()

    # ------------------------------------------------------------------
    # Structured Agent Tools
    # ------------------------------------------------------------------

    def query_sa2_sql(self, question: str) -> SQLQueryResult:
        """Tool 1: Translate natural language to validated read-only SQL and execute."""
        return self.nl2sql.query(question)

    def semantic_search_profiles(
        self,
        query: str,
        top_k: int = 5,
        doc_type: str | None = None,
        state_code: str | None = None,
    ) -> list[RetrievalHit]:
        """Tool 2: Hybrid BM25 + TF-IDF cosine search over SA2 profiles & indicators."""
        return self.retriever.search(
            query=query, top_k=top_k, doc_type=doc_type, state_code=state_code
        )

    def _resolve_region_rows(self, label: str) -> tuple[str, list[dict[str, Any]]]:
        """Resolve a state code/name, remoteness category, or SA2 name/code to rows."""
        cleaned = label.strip()
        upper = cleaned.upper()

        # Check state code or full state name.
        if upper in STATE_NAMES:
            rows = [r for r in self._records if r["state_code"] == upper]
            return f"{STATE_NAMES[upper]} ({upper})", rows
        for code, full_name in STATE_NAMES.items():
            if cleaned.lower() == full_name.lower():
                rows = [r for r in self._records if r["state_code"] == code]
                return f"{full_name} ({code})", rows

        # Check ABS remoteness category.
        for cat in REMOTENESS_CATEGORIES:
            if cleaned.lower() == cat.lower():
                rows = [r for r in self._records if r["remoteness_category"] == cat]
                return cat, rows

        # Check exact SA2 code or substring match on SA2 name.
        by_code = [r for r in self._records if r["sa2_code"] == cleaned]
        if by_code:
            return f"{by_code[0]['sa2_name']} ({by_code[0]['sa2_code']})", by_code

        by_name = [
            r for r in self._records if cleaned.lower() in r["sa2_name"].lower()
        ]
        if by_name:
            return f"{by_name[0]['sa2_name']} ({by_name[0]['state_code']})", [by_name[0]]

        return cleaned, []

    @staticmethod
    def _summarise_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}

        def _mean_or_suppressed(col: str, digits: int) -> float | str:
            vals = [float(r[col]) for r in rows if r.get(col) is not None]
            return round(float(np.mean(vals)), digits) if vals else REDACTED_MARKER

        return {
            "sa2_count": len(rows),
            "total_population": int(sum(r["population_total"] for r in rows)),
            "avg_seifa_irsd": _mean_or_suppressed("seifa_irsd_score", 1),
            "avg_diabetes_prevalence": _mean_or_suppressed("diabetes_prevalence", 2),
            "avg_mental_health_rate": _mean_or_suppressed("mental_health_rate", 2),
            "avg_gp_visits_per_capita": _mean_or_suppressed("gp_visits_per_capita", 2),
            "avg_bulk_billing_rate": _mean_or_suppressed("bulk_billing_rate", 1),
            "avg_avoidable_hospitalisations": _mean_or_suppressed(
                "avoidable_hospitalisations_per_100k", 1
            ),
            "avg_heat_stress_days": _mean_or_suppressed("heat_stress_days", 1),
            "avg_life_expectancy": _mean_or_suppressed("life_expectancy", 2),
        }

    def compare_regions(self, region_a: str, region_b: str) -> dict[str, Any]:
        """Tool 3: Compare two SA2 regions, states/territories, or remoteness categories."""
        label_a, rows_a = self._resolve_region_rows(region_a)
        label_b, rows_b = self._resolve_region_rows(region_b)

        if not rows_a or not rows_b:
            missing = []
            if not rows_a:
                missing.append(region_a)
            if not rows_b:
                missing.append(region_b)
            return {
                "found": False,
                "error": f"Could not match region(s): {', '.join(missing)}.",
                "region_a": label_a,
                "region_b": label_b,
            }

        stats_a = self._summarise_group(rows_a)
        stats_b = self._summarise_group(rows_b)
        suppress_a = stats_a.get("total_population", 0) < SMALL_CELL_THRESHOLD
        suppress_b = stats_b.get("total_population", 0) < SMALL_CELL_THRESHOLD

        if suppress_a:
            for k in _SENSITIVE_SUMMARY_KEYS:
                if k in stats_a:
                    stats_a[k] = REDACTED_MARKER
            stats_a["_privacy_suppressed"] = True
        if suppress_b:
            for k in _SENSITIVE_SUMMARY_KEYS:
                if k in stats_b:
                    stats_b[k] = REDACTED_MARKER
            stats_b["_privacy_suppressed"] = True

        deltas: dict[str, Any] = {}
        for k in stats_a:
            if k in ("sa2_count", "total_population", "_privacy_suppressed"):
                continue
            va = stats_a.get(k)
            vb = stats_b.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                deltas[k] = round(va - vb, 2)
            else:
                deltas[k] = REDACTED_MARKER

        privacy = check_privacy_suppression(rows_a + rows_b)
        return {
            "found": True,
            "region_a": {"label": label_a, "metrics": stats_a, "sa2_codes": [r["sa2_code"] for r in rows_a]},
            "region_b": {"label": label_b, "metrics": stats_b, "sa2_codes": [r["sa2_code"] for r in rows_b]},
            "deltas_a_minus_b": deltas,
            "privacy_warnings": privacy.warnings,
        }

    def detect_health_anomalies(
        self,
        metric: str = "avoidable_hospitalisations_per_100k",
        z_threshold: float = 1.5,
        state_code: str | None = None,
        remoteness_category: str | None = None,
    ) -> dict[str, Any]:
        """Tool 4: Identify statistically anomalous SA2 regions using z-scores.

        Supports optional ``state_code`` and ``remoteness_category`` filters.
        Small-cell SA2s (population < 100) are redacted before returning.
        """
        if metric not in ANOMALY_METRICS:
            metric = "avoidable_hospitalisations_per_100k"

        state_filter = state_code.strip().upper() if state_code else None
        if state_filter and state_filter not in STATE_NAMES:
            state_filter = None

        remote_filter: str | None = None
        if remoteness_category:
            rc_low = remoteness_category.strip().lower()
            for cat in REMOTENESS_CATEGORIES:
                if cat.lower() == rc_low:
                    remote_filter = cat
                    break

        cohort = list(self._records)
        if state_filter:
            cohort = [r for r in cohort if r["state_code"] == state_filter]
        if remote_filter:
            cohort = [r for r in cohort if r["remoteness_category"] == remote_filter]

        all_values = np.array(
            [float(r[metric]) for r in self._records if r.get(metric) is not None],
            dtype=np.float64,
        )
        national_mean = float(np.mean(all_values)) if all_values.size else 0.0
        national_std = (float(np.std(all_values)) or 1.0) if all_values.size else 1.0

        cohort_pairs = [
            (r, float(r[metric])) for r in cohort if r.get(metric) is not None
        ]
        if not cohort_pairs:
            return {
                "metric": metric,
                "z_threshold": z_threshold,
                "state_code": state_filter,
                "remoteness_category": remote_filter,
                "national_mean": round(national_mean, 2),
                "national_std": round(national_std, 2),
                "cohort_mean": round(national_mean, 2),
                "cohort_std": round(national_std, 2),
                "cohort_size": 0,
                "anomaly_count": 0,
                "anomalies": [],
                "privacy_warnings": [],
            }

        cohort_values = np.array([val for _, val in cohort_pairs], dtype=np.float64)
        use_cohort_stats = len(cohort_pairs) >= 3
        ref_mean = float(np.mean(cohort_values)) if use_cohort_stats else national_mean
        ref_std = (float(np.std(cohort_values)) or 1.0) if use_cohort_stats else national_std
        lower_is_worse = metric in ("seifa_irsd_score", "life_expectancy", "gp_visits_per_capita")

        anomalies: list[dict[str, Any]] = []
        for rec, val in cohort_pairs:
            z_score = (float(val) - ref_mean) / ref_std
            is_equity_outlier = (
                z_score <= -z_threshold if lower_is_worse else z_score >= z_threshold
            )
            if is_equity_outlier:
                anomalies.append(
                    {
                        "sa2_code": rec["sa2_code"],
                        "sa2_name": rec["sa2_name"],
                        "state_code": rec["state_code"],
                        "remoteness_category": rec["remoteness_category"],
                        "population_total": rec["population_total"],
                        "seifa_irsd_score": rec["seifa_irsd_score"],
                        "metric": metric,
                        "value": round(float(val), 2),
                        "z_score": round(float(z_score), 2),
                    }
                )

        anomalies.sort(
            key=lambda item: item["z_score"] if lower_is_worse else -item["z_score"]
        )
        privacy = check_privacy_suppression(anomalies)
        redacted_anomalies = privacy.metadata.get("redacted_rows", anomalies)
        return {
            "metric": metric,
            "z_threshold": z_threshold,
            "state_code": state_filter,
            "remoteness_category": remote_filter,
            "national_mean": round(national_mean, 2),
            "national_std": round(national_std, 2),
            "cohort_mean": round(ref_mean, 2),
            "cohort_std": round(ref_std, 2),
            "cohort_size": len(cohort),
            "anomaly_count": len(redacted_anomalies),
            "anomalies": redacted_anomalies,
            "privacy_warnings": privacy.warnings,
        }

    def get_state_summary(
        self, state_code: str | None = None
    ) -> list[dict[str, Any]]:
        """Tool 5: Aggregate key health and equity indicators by state/territory."""
        where = ""
        if state_code:
            code = state_code.strip().upper()
            if code in STATE_NAMES:
                where = f" WHERE state_code = '{code}'"
        sql = (
            "SELECT state_code, state_name, COUNT(*) AS sa2_count, "
            "SUM(population_total) AS total_population, "
            "ROUND(AVG(seifa_irsd_score), 1) AS avg_seifa_irsd, "
            "ROUND(AVG(diabetes_prevalence), 2) AS avg_diabetes_pct, "
            "ROUND(AVG(avoidable_hospitalisations_per_100k), 1) AS avg_avoidable_hosp, "
            "ROUND(AVG(gp_visits_per_capita), 2) AS avg_gp_visits, "
            "ROUND(AVG(life_expectancy), 2) AS avg_life_expectancy "
            f"FROM master_health_record{where} "
            "GROUP BY state_code, state_name "
            "ORDER BY avg_avoidable_hosp DESC LIMIT 20"
        )
        res = self.nl2sql.execute_sql(sql, question="State summary aggregation")
        return res.rows

    # ------------------------------------------------------------------
    # Agentic Orchestration Loop
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_region_phrase(phrase: str) -> str:
        cleaned = re.sub(
            r"\b(on|for|in|across|by|regarding|with\s+respect\s+to|in\s+terms\s+of)\s+.*$",
            "",
            phrase.strip(),
            flags=re.IGNORECASE,
        ).strip()
        return cleaned.strip(" ?.,!\"'")

    @classmethod
    def _extract_comparison_pair(cls, question: str) -> tuple[str, str] | None:
        patterns = (
            # "How does Darwin compare to Hobart?" / "How do NSW compare with VIC?"
            re.compile(
                r"\bhow\s+(?:does|do)\s+([A-Za-z0-9\s\-]+?)\s+compare\s+(?:to|with|against)\s+([A-Za-z0-9\s\-]+?)(?:[\?\.\!,]|$)",
                re.IGNORECASE,
            ),
            # "How do Darwin and Hobart compare?"
            re.compile(
                r"\bhow\s+do\s+([A-Za-z0-9\s\-]+?)\s+and\s+([A-Za-z0-9\s\-]+?)\s+compare(?:\b|[\?\.\!,]|$)",
                re.IGNORECASE,
            ),
            # "difference between Darwin and Hobart" / "gap between Major Cities and Very Remote"
            re.compile(
                r"\b(?:differences?|gap|comparison)\s+between\s+([A-Za-z0-9\s\-]+?)\s+and\s+([A-Za-z0-9\s\-]+?)(?:[\?\.\!,]|$)",
                re.IGNORECASE,
            ),
            # "compare X to/with/and/vs Y"
            re.compile(
                r"\bcompare\s+([A-Za-z0-9\s\-]+?)\s+(?:and|vs\.?|versus|with|to)\s+([A-Za-z0-9\s\-]+?)(?:[\?\.\!,]|$)",
                re.IGNORECASE,
            ),
            # "X vs/versus Y"
            re.compile(
                r"\b([A-Za-z][A-Za-z0-9\s\-]{1,28}?)\s+(?:vs\.?|versus)\s+([A-Za-z][A-Za-z0-9\s\-]{1,28}?)(?:[\?\.\!,]|$)",
                re.IGNORECASE,
            ),
        )
        for pat in patterns:
            match = pat.search(question)
            if match:
                a = cls._clean_region_phrase(match.group(1))
                b = cls._clean_region_phrase(match.group(2))
                if a and b:
                    return a, b
        return None

    @staticmethod
    def _infer_anomaly_metric(question: str) -> str:
        q = question.lower()
        if "diabetes" in q:
            return "diabetes_prevalence"
        if "mental" in q:
            return "mental_health_rate"
        if "cardio" in q or "heart" in q:
            return "cardiovascular_rate"
        if "heat" in q:
            return "heat_stress_days"
        if "seifa" in q or "disadvantag" in q:
            return "seifa_irsd_score"
        if "life expectancy" in q:
            return "life_expectancy"
        if "gp" in q or "primary care" in q:
            return "gp_visits_per_capita"
        return "avoidable_hospitalisations_per_100k"

    def ask(self, question: str) -> AgentResponse:
        """Execute a full guardrailed agent workflow for a user question."""
        overall_start = time.perf_counter()
        steps: list[ToolStep] = []
        citations: list[Citation] = []
        privacy_warnings: list[str] = []
        data_rows: list[dict[str, Any]] = []
        executed_sql: str | None = None

        # Step 1: Pre-execution safety guardrail.
        t0 = time.perf_counter()
        safety = check_prompt_safety(question)
        steps.append(
            ToolStep(
                step=1,
                tool_name="guardrail_check",
                args={"query_preview": (question or "")[:80]},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                summary=safety.reason,
                status="ok" if safety.allowed else "blocked",
            )
        )

        if not safety.allowed:
            trace = AgentTrace(
                steps=steps,
                total_latency_ms=round((time.perf_counter() - overall_start) * 1000.0, 3),
                provider=self.provider.name,
                guardrail_passed=False,
                blocked_category=safety.category,
            )
            return AgentResponse(
                question=question,
                answer=safety.reason,
                trace=trace,
                citations=[],
                data=[],
                sql=None,
                blocked=True,
                block_reason=safety.reason,
                model_used=self.provider.model,
            )

        q_clean = safety.sanitised_input or question
        if self.provider.supports_tool_calling:
            return self._ask_with_llm_tools(
                original_question=question,
                q_clean=q_clean,
                steps=steps,
                overall_start=overall_start,
                max_steps=4,
            )

        return self._ask_deterministic(
            question=question,
            q_clean=q_clean,
            steps=steps,
            overall_start=overall_start,
            execution_mode="deterministic_baseline",
        )

    def _ask_deterministic(
        self,
        question: str,
        q_clean: str | None = None,
        steps: list[ToolStep] | None = None,
        overall_start: float | None = None,
        execution_mode: str = "deterministic_baseline",
    ) -> AgentResponse:
        """Execute deterministic offline multi-tool routing for a validated question."""
        if overall_start is None:
            overall_start = time.perf_counter()
        if steps is None:
            steps = []
        if q_clean is None:
            q_clean = question.strip()

        citations: list[Citation] = []
        privacy_warnings: list[str] = []
        data_rows: list[dict[str, Any]] = []
        executed_sql: str | None = None
        q_lower = q_clean.lower()
        answer_parts: list[str] = []
        summary_stats: dict[str, Any] = {}

        # Route A: Regional comparison.
        pair = self._extract_comparison_pair(q_clean)
        if pair is not None:
            t1 = time.perf_counter()
            comp = self.compare_regions(pair[0], pair[1])
            steps.append(
                ToolStep(
                    step=len(steps) + 1,
                    tool_name="compare_regions",
                    args={"region_a": pair[0], "region_b": pair[1]},
                    latency_ms=round((time.perf_counter() - t1) * 1000.0, 3),
                    summary=(
                        f"Compared {comp['region_a']['label']} vs {comp['region_b']['label']}."
                        if comp.get("found")
                        else comp.get("error", "Comparison failed.")
                    ),
                    status="ok" if comp.get("found") else "fallback",
                )
            )
            if comp.get("found"):
                ra = comp["region_a"]
                rb = comp["region_b"]
                ma = ra["metrics"]
                mb = rb["metrics"]
                data_rows = [
                    {"region": ra["label"], **ma},
                    {"region": rb["label"], **mb},
                ]
                privacy_warnings.extend(comp.get("privacy_warnings", []))
                citations.append(
                    Citation(
                        source_type="region_comparison",
                        ref_id=",".join(ra["sa2_codes"][:3]),
                        title=ra["label"],
                        detail=(
                            f"SEIFA {ma['avg_seifa_irsd']}, Diabetes {ma['avg_diabetes_prevalence']}%, "
                            f"Avoidable hospitalisations {ma['avg_avoidable_hospitalisations']}/100k, "
                            f"Life expectancy {ma['avg_life_expectancy']} yrs."
                        ),
                    )
                )
                citations.append(
                    Citation(
                        source_type="region_comparison",
                        ref_id=",".join(rb["sa2_codes"][:3]),
                        title=rb["label"],
                        detail=(
                            f"SEIFA {mb['avg_seifa_irsd']}, Diabetes {mb['avg_diabetes_prevalence']}%, "
                            f"Avoidable hospitalisations {mb['avg_avoidable_hospitalisations']}/100k, "
                            f"Life expectancy {mb['avg_life_expectancy']} yrs."
                        ),
                    )
                )
                deltas = comp["deltas_a_minus_b"]
                summary_stats["deltas"] = deltas
                summary_stats["sa2_codes"] = list(ra["sa2_codes"]) + list(rb["sa2_codes"])
                hosp_delta = (
                    f"{deltas['avg_avoidable_hospitalisations']:+.1f}"
                    if isinstance(deltas.get("avg_avoidable_hospitalisations"), (int, float))
                    else str(deltas.get("avg_avoidable_hospitalisations", REDACTED_MARKER))
                )
                diab_delta = (
                    f"{deltas['avg_diabetes_prevalence']:+.2f} pp"
                    if isinstance(deltas.get("avg_diabetes_prevalence"), (int, float))
                    else str(deltas.get("avg_diabetes_prevalence", REDACTED_MARKER))
                )
                answer_parts.append(
                    f"Regional comparison between {ra['label']} ({ma['sa2_count']} SA2s) and "
                    f"{rb['label']} ({mb['sa2_count']} SA2s): "
                    f"average avoidable hospitalisations are {ma['avg_avoidable_hospitalisations']}/100k "
                    f"vs {mb['avg_avoidable_hospitalisations']}/100k (delta {hosp_delta}); "
                    f"diabetes prevalence is {ma['avg_diabetes_prevalence']}% vs {mb['avg_diabetes_prevalence']}% "
                    f"(delta {diab_delta}); "
                    f"SEIFA IRSD averages {ma['avg_seifa_irsd']} vs {mb['avg_seifa_irsd']}; "
                    f"and life expectancy averages {ma['avg_life_expectancy']} vs {mb['avg_life_expectancy']} years."
                )

        # Route B: Anomaly / equity gap detection.
        if not answer_parts and re.search(
            r"\b(anomal\w*|outlier\w*|equity\s+gap\w*|extreme\s+burden|hotspot\w*)\b",
            q_lower,
        ):
            metric = self._infer_anomaly_metric(q_clean)
            states = self.nl2sql._extract_states(q_clean)
            remoteness = self.nl2sql._extract_remoteness(q_clean)
            state_filter = states[0] if states else None
            remote_filter = remoteness[0] if remoteness else None
            t1 = time.perf_counter()
            anom = self.detect_health_anomalies(
                metric=metric,
                z_threshold=1.5,
                state_code=state_filter,
                remoteness_category=remote_filter,
            )
            steps.append(
                ToolStep(
                    step=len(steps) + 1,
                    tool_name="detect_health_anomalies",
                    args={
                        "metric": metric,
                        "z_threshold": 1.5,
                        "state_code": state_filter,
                        "remoteness_category": remote_filter,
                    },
                    latency_ms=round((time.perf_counter() - t1) * 1000.0, 3),
                    summary=(
                        f"Detected {anom['anomaly_count']} statistical outlier SA2s "
                        f"for {metric} (mean {anom['cohort_mean']}, SD {anom['cohort_std']})."
                    ),
                )
            )
            data_rows = anom["anomalies"]
            summary_stats["anomaly_summary"] = {
                "cohort_mean": anom["cohort_mean"],
                "cohort_std": anom["cohort_std"],
                "national_mean": anom["national_mean"],
                "national_std": anom["national_std"],
                "anomaly_count": anom["anomaly_count"],
                "cohort_size": anom["cohort_size"],
            }
            privacy_warnings.extend(anom.get("privacy_warnings", []))
            for item in data_rows[:5]:
                citations.append(
                    Citation(
                        source_type="sa2_anomaly",
                        ref_id=str(item["sa2_code"]),
                        title=f"{item['sa2_name']} ({item['state_code']})",
                        detail=f"{metric}={item['value']} (z={item['z_score']}, SEIFA {item['seifa_irsd_score']})",
                    )
                )
            scope_bits = []
            if state_filter:
                scope_bits.append(f"state {state_filter}")
            if remote_filter:
                scope_bits.append(f"remoteness '{remote_filter}'")
            scope_desc = f" within {', '.join(scope_bits)}" if scope_bits else " nationally"
            if data_rows:
                top_names = ", ".join(
                    f"{r['sa2_name']} ({r['state_code']}: {r['value']}, z={r['z_score']})"
                    for r in data_rows[:4]
                )
                answer_parts.append(
                    f"Statistical anomaly detection on {metric}{scope_desc} "
                    f"(mean {anom['cohort_mean']}, SD {anom['cohort_std']}, |z| >= 1.5) "
                    f"identified {anom['anomaly_count']} high-priority equity outlier SA2 region(s): {top_names}."
                )
            else:
                answer_parts.append(
                    f"Statistical anomaly detection on {metric}{scope_desc} "
                    f"(mean {anom['cohort_mean']}, SD {anom['cohort_std']}, |z| >= 1.5) "
                    "found no SA2 regions exceeding the outlier threshold."
                )

        # Route C: State summary.
        if not answer_parts and re.search(
            r"\b(state\s+summary|summary\s+by\s+state|all\s+states\s+summary)\b",
            q_lower,
        ):
            t1 = time.perf_counter()
            state_rows = self.get_state_summary()
            steps.append(
                ToolStep(
                    step=len(steps) + 1,
                    tool_name="get_state_summary",
                    args={"state_code": None},
                    latency_ms=round((time.perf_counter() - t1) * 1000.0, 3),
                    summary=f"Aggregated health indicators across {len(state_rows)} states/territories.",
                )
            )
            data_rows = state_rows
            for row in state_rows[:4]:
                citations.append(
                    Citation(
                        source_type="state_summary",
                        ref_id=str(row["state_code"]),
                        title=str(row["state_name"]),
                        detail=(
                            f"Avoidable hospitalisations {row['avg_avoidable_hosp']}/100k, "
                            f"Diabetes {row['avg_diabetes_pct']}%, Life expectancy {row['avg_life_expectancy']} yrs."
                        ),
                    )
                )
            if state_rows:
                highest = state_rows[0]
                lowest = state_rows[-1]
                answer_parts.append(
                    f"Across all {len(state_rows)} Australian states and territories, "
                    f"{highest['state_name']} ({highest['state_code']}) records the highest mean "
                    f"avoidable hospitalisation rate ({highest['avg_avoidable_hosp']}/100k, "
                    f"diabetes {highest['avg_diabetes_pct']}%, life expectancy {highest['avg_life_expectancy']} yrs), "
                    f"whereas {lowest['state_name']} ({lowest['state_code']}) records the lowest "
                    f"({lowest['avg_avoidable_hosp']}/100k, life expectancy {lowest['avg_life_expectancy']} yrs)."
                )

        # Route D: Primary NL-to-SQL analytical query (default when no specialist route answered).
        if not answer_parts:
            t1 = time.perf_counter()
            sql_res = self.query_sa2_sql(q_clean)
            steps.append(
                ToolStep(
                    step=len(steps) + 1,
                    tool_name="query_sa2_sql",
                    args={"question": q_clean},
                    latency_ms=round((time.perf_counter() - t1) * 1000.0, 3),
                    summary=(
                        f"Executed validated SQL returning {sql_res.row_count} row(s)."
                        if not sql_res.blocked
                        else f"SQL blocked: {sql_res.block_reason}"
                    ),
                    status="ok" if not sql_res.blocked else "blocked",
                )
            )
            executed_sql = sql_res.sql
            if sql_res.blocked:
                trace = AgentTrace(
                    steps=steps,
                    total_latency_ms=round((time.perf_counter() - overall_start) * 1000.0, 3),
                    provider=self.provider.name,
                    guardrail_passed=False,
                    blocked_category="sql_guardrail",
                )
                return AgentResponse(
                    question=question,
                    answer=sql_res.block_reason,
                    trace=trace,
                    sql=sql_res.sql,
                    blocked=True,
                    block_reason=sql_res.block_reason,
                    model_used=self.provider.model,
                )

            data_rows = sql_res.rows
            privacy_warnings.extend(sql_res.privacy_warnings)
            answer_parts.append(self._synthesise_sql_rows(sql_res))
            for row in data_rows[:5]:
                if "sa2_code" in row:
                    citations.append(
                        Citation(
                            source_type="sa2_record",
                            ref_id=str(row["sa2_code"]),
                            title=f"{row.get('sa2_name', row['sa2_code'])} ({row.get('state_code', '')})",
                            detail=", ".join(
                                f"{k}={v}"
                                for k, v in row.items()
                                if k not in ("sa2_code", "sa2_name", "state_code")
                            ),
                        )
                    )
                elif "indicator_name" in row:
                    citations.append(
                        Citation(
                            source_type="indicator_metadata",
                            ref_id=str(row["indicator_name"]),
                            title=str(row.get("display_name", row["indicator_name"])),
                            detail=f"Source: {row.get('source_agency', 'AHGD')}, Unit: {row.get('unit', '')}",
                        )
                    )
                elif "state_code" in row or "remoteness_category" in row:
                    key = row.get("state_code") or row.get("remoteness_category")
                    citations.append(
                        Citation(
                            source_type="aggregate",
                            ref_id=str(key),
                            title=str(row.get("state_name") or key),
                            detail=", ".join(f"{k}={v}" for k, v in row.items()),
                        )
                    )

        # Grounding retrieval step for contextual SA2/indicator citations.
        t2 = time.perf_counter()
        hits = self.semantic_search_profiles(q_clean, top_k=3)
        steps.append(
            ToolStep(
                step=len(steps) + 1,
                tool_name="semantic_search_profiles",
                args={"query": q_clean, "top_k": 3},
                latency_ms=round((time.perf_counter() - t2) * 1000.0, 3),
                summary=f"Retrieved {len(hits)} contextual profile/indicator hit(s) via hybrid BM25+TF-IDF RRF.",
            )
        )
        seen_refs = {c.ref_id for c in citations}
        for hit in hits:
            if hit.doc_id not in seen_refs:
                citations.append(
                    Citation(
                        source_type=str(hit.metadata.get("doc_type", "retrieval")),
                        ref_id=hit.doc_id,
                        title=hit.title,
                        detail=hit.snippet,
                    )
                )
                seen_refs.add(hit.doc_id)

        # Post-execution privacy check on returned data (enforcing redaction).
        t3 = time.perf_counter()
        post_privacy = check_privacy_suppression(data_rows)
        data_rows = post_privacy.metadata.get("redacted_rows", data_rows)
        for w in post_privacy.warnings:
            if w not in privacy_warnings:
                privacy_warnings.append(w)
        steps.append(
            ToolStep(
                step=len(steps) + 1,
                tool_name="privacy_suppression_check",
                args={"row_count": len(data_rows)},
                latency_ms=round((time.perf_counter() - t3) * 1000.0, 3),
                summary=post_privacy.reason,
                status="warning" if post_privacy.warnings else "ok",
            )
        )

        if privacy_warnings:
            answer_parts.append(f"Privacy notice: {privacy_warnings[0]}")

        final_answer = " ".join(answer_parts).strip()
        is_grounded, ungrounded = verify_numeric_grounding(
            final_answer, data_rows, summary_stats=summary_stats, question=question
        )
        trace = AgentTrace(
            steps=steps,
            total_latency_ms=round((time.perf_counter() - overall_start) * 1000.0, 3),
            provider=self.provider.name,
            guardrail_passed=True,
        )
        return AgentResponse(
            question=question,
            answer=final_answer,
            trace=trace,
            citations=citations,
            data=data_rows,
            sql=executed_sql,
            blocked=False,
            block_reason="",
            privacy_warnings=privacy_warnings,
            execution_mode=execution_mode,
            numeric_grounded=is_grounded,
            ungrounded_numbers=ungrounded,
            grounding_fallback=False,
            model_used=self.provider.model,
            llm_grounding_passed=None,
        )

    def _dispatch_tool(
        self,
        tool_call: ToolCall,
        data_rows: list[dict[str, Any]],
        citations: list[Citation],
        privacy_warnings: list[str],
        summary_stats: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str | None, str]:
        """Execute a single LLM-requested tool with guardrails and privacy redaction.

        Returns:
            ``(tool_payload, step_summary, executed_sql_or_none, status)``
        """
        name = tool_call.name
        args = tool_call.arguments or {}

        if name == "query_sa2_sql":
            q = str(args.get("question", ""))
            direct_sql = str(args.get("sql", "") or "").strip()
            if direct_sql:
                sql_res = self.nl2sql.execute_sql(direct_sql, question=q)
            else:
                sql_res = self.query_sa2_sql(q)
            if sql_res.blocked:
                return (
                    {"blocked": True, "reason": sql_res.block_reason},
                    f"SQL blocked: {sql_res.block_reason}",
                    sql_res.sql,
                    "blocked",
                )
            data_rows.extend(sql_res.rows)
            privacy_warnings.extend(
                w for w in sql_res.privacy_warnings if w not in privacy_warnings
            )
            for row in sql_res.rows[:5]:
                if "sa2_code" in row:
                    citations.append(
                        Citation(
                            source_type="sa2_record",
                            ref_id=str(row["sa2_code"]),
                            title=f"{row.get('sa2_name', row['sa2_code'])} ({row.get('state_code', '')})",
                            detail=", ".join(
                                f"{k}={v}"
                                for k, v in row.items()
                                if k not in ("sa2_code", "sa2_name", "state_code")
                            ),
                        )
                    )
                elif "state_code" in row or "remoteness_category" in row:
                    key = row.get("state_code") or row.get("remoteness_category")
                    citations.append(
                        Citation(
                            source_type="aggregate",
                            ref_id=str(key),
                            title=str(row.get("state_name") or key),
                            detail=", ".join(f"{k}={v}" for k, v in row.items()),
                        )
                    )
                elif "indicator_name" in row:
                    citations.append(
                        Citation(
                            source_type="indicator_metadata",
                            ref_id=str(row["indicator_name"]),
                            title=str(row.get("display_name", row["indicator_name"])),
                            detail=f"Source: {row.get('source_agency', 'AHGD')}, Unit: {row.get('unit', '')}",
                        )
                    )
            payload = {
                "sql": sql_res.sql,
                "row_count": sql_res.row_count,
                "rows": sql_res.rows,
                "privacy_warnings": sql_res.privacy_warnings,
            }
            return (
                payload,
                f"Executed validated SQL returning {sql_res.row_count} row(s).",
                sql_res.sql,
                "ok",
            )

        if name == "semantic_search_profiles":
            q = str(args.get("query", ""))
            top_k = max(1, min(int(args.get("top_k", 5)), 20))
            hits = self.semantic_search_profiles(
                query=q,
                top_k=top_k,
                doc_type=args.get("doc_type"),
                state_code=args.get("state_code"),
            )
            for hit in hits:
                citations.append(
                    Citation(
                        source_type=str(hit.metadata.get("doc_type", "retrieval")),
                        ref_id=hit.doc_id,
                        title=hit.title,
                        detail=hit.snippet,
                    )
                )
            payload = {"hits": [dataclasses.asdict(h) for h in hits]}
            return (
                payload,
                f"Retrieved {len(hits)} profile/indicator hit(s).",
                None,
                "ok",
            )

        if name == "compare_regions":
            comp = self.compare_regions(
                str(args.get("region_a", "")), str(args.get("region_b", ""))
            )
            if comp.get("found"):
                ra = comp["region_a"]
                rb = comp["region_b"]
                data_rows.extend(
                    [
                        {"region": ra["label"], **ra["metrics"]},
                        {"region": rb["label"], **rb["metrics"]},
                    ]
                )
                summary_stats["deltas"] = comp.get("deltas_a_minus_b", {})
                summary_stats["sa2_codes"] = list(ra["sa2_codes"]) + list(rb["sa2_codes"])
                privacy_warnings.extend(
                    w for w in comp.get("privacy_warnings", []) if w not in privacy_warnings
                )
                for reg in (ra, rb):
                    citations.append(
                        Citation(
                            source_type="region_comparison",
                            ref_id=",".join(reg["sa2_codes"][:3]),
                            title=reg["label"],
                            detail=json.dumps(reg["metrics"]),
                        )
                    )
            return (
                comp,
                (
                    f"Compared {comp['region_a']['label']} vs {comp['region_b']['label']}."
                    if comp.get("found")
                    else str(comp.get("error", "Comparison failed."))
                ),
                None,
                "ok" if comp.get("found") else "fallback",
            )

        if name == "detect_health_anomalies":
            anom = self.detect_health_anomalies(
                metric=str(args.get("metric", "avoidable_hospitalisations_per_100k")),
                z_threshold=float(args.get("z_threshold", 1.5)),
                state_code=args.get("state_code"),
                remoteness_category=args.get("remoteness_category"),
            )
            data_rows.extend(anom["anomalies"])
            summary_stats["anomaly_summary"] = {
                "cohort_mean": anom["cohort_mean"],
                "cohort_std": anom["cohort_std"],
                "national_mean": anom["national_mean"],
                "national_std": anom["national_std"],
                "anomaly_count": anom["anomaly_count"],
                "cohort_size": anom["cohort_size"],
            }
            privacy_warnings.extend(
                w for w in anom.get("privacy_warnings", []) if w not in privacy_warnings
            )
            for item in anom["anomalies"][:5]:
                citations.append(
                    Citation(
                        source_type="sa2_anomaly",
                        ref_id=str(item["sa2_code"]),
                        title=f"{item['sa2_name']} ({item['state_code']})",
                        detail=f"{anom['metric']}={item['value']} (z={item['z_score']})",
                    )
                )
            return (
                anom,
                f"Detected {anom['anomaly_count']} outlier SA2(s) for {anom['metric']}.",
                None,
                "ok",
            )

        if name == "get_state_summary":
            rows = self.get_state_summary(state_code=args.get("state_code"))
            data_rows.extend(rows)
            for row in rows[:5]:
                citations.append(
                    Citation(
                        source_type="state_summary",
                        ref_id=str(row["state_code"]),
                        title=str(row["state_name"]),
                        detail=", ".join(f"{k}={v}" for k, v in row.items()),
                    )
                )
            return (
                {"rows": rows},
                f"Aggregated state summary for {len(rows)} state(s)/territories.",
                None,
                "ok",
            )

        return (
            {"error": f"Unknown tool '{name}'."},
            f"Unknown tool '{name}' requested.",
            None,
            "error",
        )

    def _ask_with_llm_tools(
        self,
        original_question: str,
        q_clean: str,
        steps: list[ToolStep],
        overall_start: float,
        max_steps: int = 4,
    ) -> AgentResponse:
        """Run a capped multi-step native tool-calling loop driven by the LLM."""
        system_prompt = (
            "You are the AHGD Australian Health Geography Analyst. Use the provided tools "
            "to answer population-level SA2 health geography questions accurately in British English.\n"
            "SQLite table `master_health_record` columns: "
            "sa2_code, sa2_name, state_code, state_name, remoteness_category, "
            "population_total, median_age, seifa_irsd_score, seifa_irsd_decile, "
            "diabetes_prevalence, mental_health_rate, cardiovascular_rate, "
            "gp_visits_per_capita, bulk_billing_rate, avoidable_hospitalisations_per_100k, "
            "heat_stress_days, life_expectancy, small_cell_suppressed.\n"
            "Valid state_code values: NSW, VIC, QLD, WA, SA, TAS, NT, ACT.\n"
            "Valid remoteness_category values: 'Major Cities', 'Inner Regional', "
            "'Outer Regional', 'Remote', 'Very Remote'.\n"
            "Tool guidance:\n"
            "- For structured SQL queries, call `query_sa2_sql` with a read-only SQLite SELECT "
            "query in `sql` (LIMIT <= 100, include `sa2_code` and `sa2_name` for SA2 queries).\n"
            "- For 2-region comparisons, call `compare_regions(region_a, region_b)` using canonical "
            "state codes, remoteness categories, or SA2 names.\n"
            "- For statistical outlier/anomaly queries, call `detect_health_anomalies`.\n"
            "- Cite ONLY exact figures returned by the tools. Never fabricate numbers, never swap values "
            "between entities, and never disclose suppressed small-cell clinical values (report them as [SUPPRESSED])."
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": q_clean}]
        data_rows: list[dict[str, Any]] = []
        citations: list[Citation] = []
        privacy_warnings: list[str] = []
        summary_stats: dict[str, Any] = {}
        executed_sql: str | None = None
        final_answer = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        def _accumulate_tokens(turn_resp: Any) -> None:
            nonlocal prompt_tokens, completion_tokens, total_tokens
            usage = getattr(turn_resp, "usage", None) or {}
            pt = int(getattr(turn_resp, "prompt_tokens", 0) or usage.get("prompt_tokens", 0))
            ct = int(
                getattr(turn_resp, "completion_tokens", 0)
                or usage.get("completion_tokens", 0)
            )
            tt = int(
                getattr(turn_resp, "total_tokens", 0)
                or usage.get("total_tokens", 0)
                or (pt + ct)
            )
            prompt_tokens += pt
            completion_tokens += ct
            total_tokens += tt

        try:
            for _ in range(max_steps):
                turn = self.provider.chat_with_tools(
                    messages=messages,
                    tools=AGENT_TOOL_SCHEMAS,
                    system_prompt=system_prompt,
                    temperature=0.0,
                    max_tokens=512,
                )
                _accumulate_tokens(turn)
                if not turn.tool_calls:
                    final_answer = (turn.content or "").strip()
                    break

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": turn.content,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in turn.tool_calls
                    ],
                }
                if getattr(turn, "raw_parts", None):
                    assistant_msg["raw_parts"] = list(turn.raw_parts)
                messages.append(assistant_msg)

                for tc in turn.tool_calls:
                    t_step = time.perf_counter()
                    payload, summary, sql_used, status = self._dispatch_tool(
                        tc, data_rows, citations, privacy_warnings, summary_stats
                    )
                    if sql_used:
                        executed_sql = sql_used
                    steps.append(
                        ToolStep(
                            step=len(steps) + 1,
                            tool_name=tc.name,
                            args=dict(tc.arguments),
                            latency_ms=round((time.perf_counter() - t_step) * 1000.0, 3),
                            summary=summary,
                            status=status,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(payload),
                        }
                    )

            if not final_answer:
                # Final synthesis turn without further tool calls when max_steps is reached.
                final_turn = self.provider.chat_with_tools(
                    messages=messages,
                    tools=[],
                    system_prompt=system_prompt,
                    temperature=0.0,
                    max_tokens=512,
                )
                _accumulate_tokens(final_turn)
                final_answer = (final_turn.content or "").strip()
        except Exception as exc:
            logger.warning(
                "LLM provider '%s' failed (%s); falling back to deterministic baseline.",
                self.provider.name,
                type(exc).__name__,
            )
            steps.append(
                ToolStep(
                    step=len(steps) + 1,
                    tool_name="llm_provider_fallback",
                    args={"provider": self.provider.name},
                    latency_ms=round((time.perf_counter() - overall_start) * 1000.0, 3),
                    summary=(
                        f"Provider unavailable ({type(exc).__name__}); "
                        "fell back to deterministic baseline."
                    ),
                    status="fallback",
                )
            )
            return self._ask_deterministic(
                question=original_question,
                q_clean=q_clean,
                steps=steps,
                overall_start=overall_start,
                execution_mode="deterministic_fallback",
            )

        # Post-execution privacy check & redaction enforcement.
        t_priv = time.perf_counter()
        post_privacy = check_privacy_suppression(data_rows)
        data_rows = post_privacy.metadata.get("redacted_rows", data_rows)
        for w in post_privacy.warnings:
            if w not in privacy_warnings:
                privacy_warnings.append(w)
        steps.append(
            ToolStep(
                step=len(steps) + 1,
                tool_name="privacy_suppression_check",
                args={"row_count": len(data_rows)},
                latency_ms=round((time.perf_counter() - t_priv) * 1000.0, 3),
                summary=post_privacy.reason,
                status="warning" if post_privacy.warnings else "ok",
            )
        )

        if privacy_warnings and "privacy" not in final_answer.lower():
            final_answer = f"{final_answer} Privacy notice: {privacy_warnings[0]}".strip()

        t_ground = time.perf_counter()
        is_grounded, ungrounded = verify_numeric_grounding(
            final_answer,
            data_rows,
            summary_stats=summary_stats,
            question=original_question,
        )
        llm_grounding_passed = is_grounded
        grounding_fallback = False
        returned_grounded = is_grounded
        if not is_grounded:
            grounding_fallback = True
            returned_grounded = True
            final_answer = self._build_grounded_fallback_summary(
                data_rows=data_rows,
                summary_stats=summary_stats,
                privacy_warnings=privacy_warnings,
            )
            steps.append(
                ToolStep(
                    step=len(steps) + 1,
                    tool_name="grounding_verification",
                    args={"ungrounded_count": len(ungrounded)},
                    latency_ms=round((time.perf_counter() - t_ground) * 1000.0, 3),
                    summary=(
                        f"Ungrounded LLM claim(s) detected ({', '.join(ungrounded[:5])}); "
                        "replaced answer with verified deterministic summary from tool rows."
                    ),
                    status="fallback",
                )
            )

        trace = AgentTrace(
            steps=steps,
            total_latency_ms=round((time.perf_counter() - overall_start) * 1000.0, 3),
            provider=self.provider.name,
            guardrail_passed=True,
        )
        return AgentResponse(
            question=original_question,
            answer=final_answer,
            trace=trace,
            citations=citations,
            data=data_rows,
            sql=executed_sql,
            blocked=False,
            block_reason="",
            privacy_warnings=privacy_warnings,
            execution_mode="llm_tool_calling",
            numeric_grounded=returned_grounded,
            ungrounded_numbers=ungrounded,
            grounding_fallback=grounding_fallback,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model_used=self.provider.model,
            llm_grounding_passed=llm_grounding_passed,
        )

    @staticmethod
    def _build_grounded_fallback_summary(
        data_rows: list[dict[str, Any]],
        summary_stats: dict[str, Any],
        privacy_warnings: list[str],
    ) -> str:
        """Build a verified deterministic summary strictly from executed tool rows."""
        if not data_rows:
            base = (
                "The model response could not be verified against tool outputs and "
                "no tabular rows were returned for this query."
            )
        else:
            first = data_rows[0]
            if "region" in first and len(data_rows) >= 2:
                ra = data_rows[0]
                rb = data_rows[1]
                deltas = summary_stats.get("deltas", {})
                hosp_delta = (
                    f"{deltas['avg_avoidable_hospitalisations']:+.1f}"
                    if isinstance(deltas.get("avg_avoidable_hospitalisations"), (int, float))
                    else str(deltas.get("avg_avoidable_hospitalisations", REDACTED_MARKER))
                )
                diab_delta = (
                    f"{deltas['avg_diabetes_prevalence']:+.2f} pp"
                    if isinstance(deltas.get("avg_diabetes_prevalence"), (int, float))
                    else str(deltas.get("avg_diabetes_prevalence", REDACTED_MARKER))
                )
                base = (
                    f"Verified regional comparison between {ra['region']} ({ra.get('sa2_count', 0)} SA2s) and "
                    f"{rb['region']} ({rb.get('sa2_count', 0)} SA2s): "
                    f"average avoidable hospitalisations are {ra.get('avg_avoidable_hospitalisations')}/100k "
                    f"vs {rb.get('avg_avoidable_hospitalisations')}/100k (delta {hosp_delta}); "
                    f"diabetes prevalence is {ra.get('avg_diabetes_prevalence')}% vs {rb.get('avg_diabetes_prevalence')}% "
                    f"(delta {diab_delta}); "
                    f"SEIFA IRSD averages {ra.get('avg_seifa_irsd')} vs {rb.get('avg_seifa_irsd')}; "
                    f"and life expectancy averages {ra.get('avg_life_expectancy')} vs {rb.get('avg_life_expectancy')} years."
                )
            elif "z_score" in first and "metric" in first:
                metric = first["metric"]
                top_names = ", ".join(
                    f"{r['sa2_name']} ({r['state_code']}: {r['value']}, z={r['z_score']})"
                    for r in data_rows[:4]
                )
                base = (
                    f"Verified statistical anomaly detection on {metric} "
                    f"identified {len(data_rows)} equity outlier SA2 region(s): {top_names}."
                )
            elif "sa2_name" in first:
                highlights = []
                for row in data_rows[:3]:
                    if "sa2_name" not in row:
                        highlights.append(", ".join(f"{k}={v}" for k, v in list(row.items())[:4]))
                        continue
                    bits = [f"{row['sa2_name']} ({row.get('state_code', '')})"]
                    if "avoidable_hospitalisations_per_100k" in row:
                        bits.append(
                            f"avoidable hospitalisations {row['avoidable_hospitalisations_per_100k']}/100k"
                        )
                    if "diabetes_prevalence" in row:
                        bits.append(f"diabetes {row['diabetes_prevalence']}%")
                    if "seifa_irsd_score" in row:
                        bits.append(f"SEIFA {row['seifa_irsd_score']}")
                    if "life_expectancy" in row:
                        bits.append(f"life expectancy {row['life_expectancy']} yrs")
                    highlights.append("; ".join(bits))
                base = (
                    f"Verified tool results returned {len(data_rows)} SA2 region(s). "
                    f"Top results: {' | '.join(highlights)}."
                )
            elif "state_code" in first and "sa2_count" in first:
                parts = [
                    f"{r.get('state_code', r.get('sa2_name', r.get('region', 'region')))}: "
                    f"{r.get('avg_avoidable_hosp', 'N/A')}/100k avoidable hospitalisations, "
                    f"{r.get('avg_diabetes_pct', 'N/A')}% diabetes"
                    for r in data_rows[:5]
                    if "state_code" in r
                ]
                base = "Verified state summary: " + " | ".join(parts) + "."
            else:
                summary_kv = ", ".join(f"{k}={v}" for k, v in first.items())
                base = f"Verified tool output ({len(data_rows)} row(s)): {summary_kv}."

        if privacy_warnings and "privacy" not in base.lower():
            base = f"{base} Privacy notice: {privacy_warnings[0]}"
        return base

    @staticmethod
    def _synthesise_sql_rows(sql_res: SQLQueryResult) -> str:
        if sql_res.row_count == 0:
            return (
                f"{sql_res.explanation} No matching SA2 records were found for "
                "the specified criteria."
            )
        first = sql_res.rows[0]
        if "sa2_name" in first:
            highlights = []
            for row in sql_res.rows[:3]:
                bits = [f"{row['sa2_name']} ({row.get('state_code', '')})"]
                if "avoidable_hospitalisations_per_100k" in row:
                    bits.append(
                        f"avoidable hospitalisations {row['avoidable_hospitalisations_per_100k']}/100k"
                    )
                if "diabetes_prevalence" in row:
                    bits.append(f"diabetes {row['diabetes_prevalence']}%")
                if "seifa_irsd_score" in row:
                    bits.append(f"SEIFA {row['seifa_irsd_score']}")
                if "life_expectancy" in row:
                    bits.append(f"life expectancy {row['life_expectancy']} yrs")
                highlights.append("; ".join(bits))
            return (
                f"{sql_res.explanation} Returned {sql_res.row_count} SA2 region(s). "
                f"Top results: {' | '.join(highlights)}."
            )
        if "remoteness_category" in first and "sa2_count" in first:
            parts = [
                f"{r['remoteness_category']}: {r['avg_avoidable_hosp']}/100k avoidable hospitalisations, "
                f"{r['avg_diabetes_pct']}% diabetes, {r['avg_life_expectancy']} yrs life expectancy"
                for r in sql_res.rows
            ]
            return f"{sql_res.explanation} " + " | ".join(parts) + "."
        if "state_code" in first and "sa2_count" in first:
            parts = [
                f"{r['state_code']}: {r['avg_avoidable_hosp']}/100k avoidable hospitalisations, "
                f"{r['avg_diabetes_pct']}% diabetes"
                for r in sql_res.rows[:5]
            ]
            return f"{sql_res.explanation} Leading states/territories: " + " | ".join(parts) + "."
        if "indicator_name" in first:
            names = ", ".join(str(r["indicator_name"]) for r in sql_res.rows[:6])
            return (
                f"{sql_res.explanation} Available indicators ({sql_res.row_count} total) "
                f"include: {names}."
            )
        summary_kv = ", ".join(f"{k}={v}" for k, v in first.items())
        return f"{sql_res.explanation} Summary: {summary_kv}."
