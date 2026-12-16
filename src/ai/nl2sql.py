"""Safe Natural Language to SQL (NL-to-SQL) engine for AHGD V3.

Supports both LLM-assisted SQL generation (when an external provider is
configured) and a rich deterministic semantic parser for offline/local
execution. Every generated or user-supplied query is validated through
``validate_readonly_sql`` prior to execution on SQLite.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

from src.ai.guardrails import (
    ALLOWED_TABLES,
    MAX_SQL_LIMIT,
    check_privacy_suppression,
    check_prompt_safety,
    validate_readonly_sql,
)
from src.ai.providers import LLMProvider, get_provider
from src.ai.sample_data import SAMPLE_SA2_RECORDS, TABLE_SCHEMAS, create_sqlite_db

SAFE_SQLITE_FUNCTIONS: frozenset[str] = frozenset(
    {
        "abs",
        "avg",
        "coalesce",
        "count",
        "glob",
        "ifnull",
        "length",
        "like",
        "lower",
        "max",
        "min",
        "nullif",
        "round",
        "substr",
        "sum",
        "upper",
        "typeof",
        "cast",
        "instr",
        "trim",
        "ltrim",
        "rtrim",
    }
)

SQLITE_PROGRESS_INTERVAL: int = 1000
# 250 callbacks * 1,000 VM ops = 250,000 SQLite VM step budget (scales to 2,473+ SA2s
# while still aborting runaway joins or resource-exhaustion queries).
SQLITE_MAX_PROGRESS_CALLBACKS: int = 250

# Full state/territory names and capital aliases (case-insensitive).
_STATE_FULL_NAME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("NSW", re.compile(r"\bnew\s+south\s+wales\b", re.IGNORECASE)),
    ("VIC", re.compile(r"\bvictoria\b", re.IGNORECASE)),
    ("QLD", re.compile(r"\bqueensland\b", re.IGNORECASE)),
    ("WA", re.compile(r"\bwestern\s+australia\b", re.IGNORECASE)),
    ("SA", re.compile(r"\bsouth\s+australia\b", re.IGNORECASE)),
    ("TAS", re.compile(r"\btasmania\b", re.IGNORECASE)),
    ("NT", re.compile(r"\bnorthern\s+territory\b", re.IGNORECASE)),
    ("ACT", re.compile(r"\b(australian\s+capital\s+territory|canberra)\b", re.IGNORECASE)),
]

# Exact uppercase state/territory abbreviations (case-sensitive to avoid English words like "act").
_STATE_UPPER_CODE_REGEX = re.compile(r"\b(NSW|VIC|QLD|WA|SA|TAS|NT|ACT)\b")

# Explicit prepositional phrases (e.g. "in sa", "for act"), guarding against "act as/freely/like/on".
_STATE_PREP_REGEX = re.compile(
    r"\b(?:in|for|across|from|of)\s+(nsw|vic|qld|wa|sa|tas|nt|act)\b(?!\s+(?:as|freely|like|on)\b)",
    re.IGNORECASE,
)

_CANONICAL_STATE_ORDER: tuple[str, ...] = (
    "NSW",
    "VIC",
    "QLD",
    "WA",
    "SA",
    "TAS",
    "NT",
    "ACT",
)


def _make_readonly_authorizer(
    allowed_tables: frozenset[str] = ALLOWED_TABLES,
    allowed_functions: frozenset[str] = SAFE_SQLITE_FUNCTIONS,
):
    """Build a strict SQLite authorizer callback permitting read-only queries only."""
    allowed_tables_lower = frozenset(t.lower() for t in allowed_tables)
    allowed_funcs_lower = frozenset(f.lower() for f in allowed_functions)

    def _authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        source: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if arg1 and arg1.lower() in allowed_tables_lower:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            if arg2 and arg2.lower() in allowed_funcs_lower:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    return _authorizer

# Order matters: check "Very Remote" before "Remote".
_REMOTENESS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Very Remote", re.compile(r"\bvery\s+remote\b", re.IGNORECASE)),
    ("Major Cities", re.compile(r"\b(major\s+cit(y|ies)|metropolitan|urban)\b", re.IGNORECASE)),
    ("Inner Regional", re.compile(r"\binner\s+regional\b", re.IGNORECASE)),
    ("Outer Regional", re.compile(r"\bouter\s+regional\b", re.IGNORECASE)),
    ("Remote", re.compile(r"\bremote\b", re.IGNORECASE)),
]

# (column_name, human_label, default_desc_for_worst, regex)
_METRIC_SPECS: list[tuple[str, str, bool, re.Pattern[str]]] = [
    (
        "avoidable_hospitalisations_per_100k",
        "avoidable hospitalisations per 100,000",
        True,
        re.compile(
            r"\b(avoidable\s+hospitali[sz]ations?|preventable\s+hospitali[sz]ations?|hospitali[sz]ations?|pph)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "diabetes_prevalence",
        "diabetes prevalence (%)",
        True,
        re.compile(r"\b(diabetes|diabetic)\b", re.IGNORECASE),
    ),
    (
        "mental_health_rate",
        "mental health rate (%)",
        True,
        re.compile(r"\b(mental\s+health|depression|anxiety)\b", re.IGNORECASE),
    ),
    (
        "cardiovascular_rate",
        "cardiovascular disease rate (%)",
        True,
        re.compile(r"\b(cardiovascular|heart\s+disease|cvd)\b", re.IGNORECASE),
    ),
    (
        "seifa_irsd_score",
        "SEIFA IRSD disadvantage score",
        False,
        re.compile(r"\b(seifa|irsd|disadvantag\w*|socio-?economic)\b", re.IGNORECASE),
    ),
    (
        "life_expectancy",
        "life expectancy (years)",
        False,
        re.compile(r"\b(life\s+expectancy|longevity)\b", re.IGNORECASE),
    ),
    (
        "gp_visits_per_capita",
        "GP visits per capita",
        False,
        re.compile(r"\b(gp\s+visits?|gp\s+attendances?|primary\s+care|doctor\s+visits?)\b", re.IGNORECASE),
    ),
    (
        "bulk_billing_rate",
        "bulk-billing rate (%)",
        False,
        re.compile(r"\b(bulk[\s-]?billing)\b", re.IGNORECASE),
    ),
    (
        "heat_stress_days",
        "extreme heat stress days",
        True,
        re.compile(r"\b(heat\s+stress|extreme\s+heat|hot\s+days|hottest|temperature)\b", re.IGNORECASE),
    ),
    (
        "population_total",
        "total population",
        True,
        re.compile(r"\b(population|populous|largest\s+sa2|smallest\s+sa2|residents)\b", re.IGNORECASE),
    ),
    (
        "median_age",
        "median age (years)",
        True,
        re.compile(r"\b(median\s+age|oldest|youngest|ageing|aging)\b", re.IGNORECASE),
    ),
    (
        "data_quality_score",
        "data quality score",
        False,
        re.compile(r"\b(data\s+quality|completeness)\b", re.IGNORECASE),
    ),
]

_LIMIT_NUMBER_REGEX = re.compile(
    r"\b(?:top|bottom|highest|lowest|worst|best|first|limit)\s+(\d{1,3})\b",
    re.IGNORECASE,
)

_THRESHOLD_REGEX = re.compile(
    r"\b(above|over|greater\s+than|more\s+than|exceeding|>=|>|below|under|less\s+than|fewer\s+than|<=|<)\s*(\d+(?:\.\d+)?)\s*%?",
    re.IGNORECASE,
)


@dataclass
class SQLQueryResult:
    """Structured result of an NL-to-SQL or direct read-only SQL execution."""

    question: str
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    execution_ms: float
    explanation: str
    blocked: bool = False
    block_reason: str = ""
    privacy_warnings: list[str] = field(default_factory=list)


class NL2SQLEngine:
    """Translates natural-language health geography questions into safe SQL."""

    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self.conn = conn if conn is not None else create_sqlite_db(":memory:")
        self.provider = provider if provider is not None else get_provider()
        self._sa2_names = [
            (str(r["sa2_code"]), str(r["sa2_name"])) for r in SAMPLE_SA2_RECORDS
        ]

    @staticmethod
    def schema_prompt() -> str:
        """Return a concise schema description for LLM-assisted SQL generation."""
        lines = ["SQLite schema for AHGD V3:"]
        for table, cols in TABLE_SCHEMAS.items():
            col_list = ", ".join(f"{name} ({dtype})" for name, dtype in cols)
            lines.append(f"- {table}: {col_list}")
        lines.append(
            "Valid state_code values: NSW, VIC, QLD, WA, SA, TAS, NT, ACT. "
            "Valid remoteness_category values: 'Major Cities', 'Inner Regional', "
            "'Outer Regional', 'Remote', 'Very Remote'."
        )
        lines.append(
            "Rules: Return ONLY a single read-only SELECT statement using "
            "approved tables and LIMIT <= 100. Small-cell SA2 rows "
            "(population_total < 100, small_cell_suppressed = 1) have NULL "
            "clinical values by design."
        )
        return "\n".join(lines)

    def _extract_states(self, question: str) -> list[str]:
        found_set: set[str] = set()
        for code, pat in _STATE_FULL_NAME_PATTERNS:
            if pat.search(question):
                found_set.add(code)
        for match in _STATE_UPPER_CODE_REGEX.finditer(question):
            found_set.add(match.group(1))
        for match in _STATE_PREP_REGEX.finditer(question):
            found_set.add(match.group(1).upper())
        return [code for code in _CANONICAL_STATE_ORDER if code in found_set]

    def _extract_remoteness(self, question: str) -> list[str]:
        found: list[str] = []
        working = question
        for label, pat in _REMOTENESS_PATTERNS:
            if pat.search(working):
                found.append(label)
                working = pat.sub(" ", working)
        return found

    def _extract_metrics(self, question: str) -> list[tuple[str, str, bool]]:
        found: list[tuple[str, str, bool]] = []
        for col, label, worse_high, pat in _METRIC_SPECS:
            if pat.search(question):
                found.append((col, label, worse_high))
        return found

    def _extract_limit(self, question: str, default: int = 10) -> int:
        match = _LIMIT_NUMBER_REGEX.search(question)
        if match:
            n = int(match.group(1))
            return max(1, min(n, 100))
        return default

    def _find_mentioned_sa2s(self, question: str) -> list[str]:
        q_lower = question.lower()
        matches: list[str] = []
        for code, name in self._sa2_names:
            if code in q_lower:
                matches.append(code)
                continue
            # Match full SA2 name or primary suburb prefix (length >= 5)
            primary = name.split(" - ")[0].strip().lower()
            if name.lower() in q_lower or (
                len(primary) >= 5 and re.search(rf"\b{re.escape(primary)}\b", q_lower)
            ):
                matches.append(code)
        return matches

    def _parse_deterministic_sql(self, question: str) -> tuple[str, str]:
        q_lower = question.lower()
        states = self._extract_states(question)
        remoteness = self._extract_remoteness(question)
        metrics = self._extract_metrics(question)
        limit = self._extract_limit(question, default=10)

        # 1. Schema / data dictionary / indicator metadata questions.
        if re.search(
            r"\b(schema|indicators?|data\s+dictionary|what\s+metrics|available\s+columns?|metadata|sources?)\b",
            q_lower,
        ) and not states and not remoteness:
            sql = (
                "SELECT indicator_name, display_name, unit, source_agency, reference_range "
                "FROM indicator_metadata ORDER BY indicator_name LIMIT 25"
            )
            return sql, "Retrieving AHGD V3 indicator catalogue and source metadata."

        # 2. Specific SA2 region lookup (if 1-4 specific SA2s are named).
        mentioned_sa2s = self._find_mentioned_sa2s(question)
        if mentioned_sa2s and not re.search(r"\b(average|by\s+state|by\s+remoteness)\b", q_lower):
            quoted = ", ".join(f"'{c}'" for c in mentioned_sa2s[:10])
            sql = (
                "SELECT sa2_code, sa2_name, state_code, remoteness_category, "
                "population_total, seifa_irsd_score, diabetes_prevalence, "
                "mental_health_rate, gp_visits_per_capita, "
                "avoidable_hospitalisations_per_100k, heat_stress_days, life_expectancy "
                f"FROM master_health_record WHERE sa2_code IN ({quoted}) "
                "ORDER BY avoidable_hospitalisations_per_100k DESC NULLS LAST LIMIT 20"
            )
            return sql, f"Looking up health profile(s) for {len(mentioned_sa2s)} matched SA2 region(s)."

        # Build reusable WHERE clause.
        where_clauses: list[str] = []
        if states:
            if len(states) == 1:
                where_clauses.append(f"state_code = '{states[0]}'")
            else:
                quoted = ", ".join(f"'{s}'" for s in states)
                where_clauses.append(f"state_code IN ({quoted})")
        if remoteness:
            if len(remoteness) == 1:
                where_clauses.append(f"remoteness_category = '{remoteness[0]}'")
            else:
                quoted = ", ".join(f"'{r}'" for r in remoteness)
                where_clauses.append(f"remoteness_category IN ({quoted})")

        # 3. Threshold / anomaly filter (e.g., "diabetes above 10%", "seifa below 850").
        thresh_match = _THRESHOLD_REGEX.search(question)
        if thresh_match and metrics:
            op_word = thresh_match.group(1).lower()
            val = float(thresh_match.group(2))
            col, label, _ = metrics[0]
            if op_word in ("above", "over", "greater than", "more than", "exceeding", ">"):
                op = ">"
            elif op_word == ">=":
                op = ">="
            elif op_word in ("below", "under", "less than", "fewer than", "<"):
                op = "<"
            else:
                op = "<="
            where_clauses.append(f"{col} {op} {val}")
            where_sql = " WHERE " + " AND ".join(where_clauses)
            order_dir = "DESC" if op in (">", ">=") else "ASC"
            select_cols = list(
                dict.fromkeys(
                    [
                        "sa2_code",
                        "sa2_name",
                        "state_code",
                        "remoteness_category",
                        "population_total",
                        "seifa_irsd_score",
                        col,
                        "avoidable_hospitalisations_per_100k",
                        "life_expectancy",
                    ]
                )
            )
            sql = (
                f"SELECT {', '.join(select_cols)} "
                f"FROM master_health_record{where_sql} "
                f"ORDER BY {col} {order_dir} NULLS LAST LIMIT {limit}"
            )
            return (
                sql,
                f"Filtering SA2 regions by {label} threshold.",
            )

        # 4. Aggregation by remoteness category.
        wants_group_remoteness = bool(
            re.search(
                r"\b(by\s+remoteness|across\s+remoteness|remoteness\s+categor|urban\s+vs\.?\s+rural|city\s+vs\.?\s+remote)\b",
                q_lower,
            )
        ) or (len(remoteness) >= 2 and re.search(r"\b(compare|versus|vs\.?|difference|average|mean)\b", q_lower))

        if wants_group_remoteness:
            where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
            sql = (
                "SELECT remoteness_category, COUNT(*) AS sa2_count, "
                "SUM(population_total) AS total_population, "
                "ROUND(AVG(seifa_irsd_score), 1) AS avg_seifa_irsd, "
                "ROUND(AVG(diabetes_prevalence), 2) AS avg_diabetes_pct, "
                "ROUND(AVG(avoidable_hospitalisations_per_100k), 1) AS avg_avoidable_hosp, "
                "ROUND(AVG(gp_visits_per_capita), 2) AS avg_gp_visits, "
                "ROUND(AVG(life_expectancy), 2) AS avg_life_expectancy "
                f"FROM master_health_record{where_sql} "
                "GROUP BY remoteness_category "
                "ORDER BY avg_avoidable_hosp DESC LIMIT 20"
            )
            return sql, "Aggregating key health and socio-economic indicators by ABS remoteness category."

        # 5. Aggregation by state/territory.
        wants_group_state = bool(
            re.search(
                r"\b(by\s+state|across\s+states?|per\s+state|each\s+state|state\s+summary|state\s+comparison|states?\s+and\s+territor)\b",
                q_lower,
            )
        ) or (len(states) >= 2 and re.search(r"\b(compare|versus|vs\.?|difference|average|mean)\b", q_lower))

        if wants_group_state:
            where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
            sql = (
                "SELECT state_code, state_name, COUNT(*) AS sa2_count, "
                "SUM(population_total) AS total_population, "
                "ROUND(AVG(seifa_irsd_score), 1) AS avg_seifa_irsd, "
                "ROUND(AVG(diabetes_prevalence), 2) AS avg_diabetes_pct, "
                "ROUND(AVG(mental_health_rate), 2) AS avg_mental_health_pct, "
                "ROUND(AVG(avoidable_hospitalisations_per_100k), 1) AS avg_avoidable_hosp, "
                "ROUND(AVG(life_expectancy), 2) AS avg_life_expectancy "
                f"FROM master_health_record{where_sql} "
                "GROUP BY state_code, state_name "
                "ORDER BY avg_avoidable_hosp DESC LIMIT 20"
            )
            return sql, "Aggregating population and health outcomes by Australian state and territory."

        # 6. Correlation / socio-economic equity analysis.
        if re.search(r"\b(correlat\w*|relationship|equity\s+gap|disparit\w*|seifa.*vs|disadvantage.*health)\b", q_lower):
            where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
            sql = (
                "SELECT seifa_irsd_decile, COUNT(*) AS sa2_count, "
                "ROUND(AVG(seifa_irsd_score), 1) AS avg_seifa_irsd, "
                "ROUND(AVG(diabetes_prevalence), 2) AS avg_diabetes_pct, "
                "ROUND(AVG(avoidable_hospitalisations_per_100k), 1) AS avg_avoidable_hosp, "
                "ROUND(AVG(gp_visits_per_capita), 2) AS avg_gp_visits, "
                "ROUND(AVG(life_expectancy), 2) AS avg_life_expectancy "
                f"FROM master_health_record{where_sql} "
                "GROUP BY seifa_irsd_decile "
                "ORDER BY seifa_irsd_decile ASC LIMIT 20"
            )
            return sql, "Analysing the socio-economic gradient across SEIFA IRSD deciles."

        # 7. Overall national/filtered summary average or count.
        if re.search(r"\b(average|mean|overall|national\s+summary|how\s+many|count\s+of|total\s+population)\b", q_lower) and not re.search(
            r"\b(top|bottom|highest|lowest|worst|best|rank)\b", q_lower
        ):
            where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
            sql = (
                "SELECT COUNT(*) AS sa2_count, "
                "SUM(population_total) AS total_population, "
                "ROUND(AVG(seifa_irsd_score), 1) AS avg_seifa_irsd, "
                "ROUND(AVG(diabetes_prevalence), 2) AS avg_diabetes_pct, "
                "ROUND(AVG(mental_health_rate), 2) AS avg_mental_health_pct, "
                "ROUND(AVG(avoidable_hospitalisations_per_100k), 1) AS avg_avoidable_hosp, "
                "ROUND(AVG(gp_visits_per_capita), 2) AS avg_gp_visits, "
                "ROUND(AVG(bulk_billing_rate), 1) AS avg_bulk_billing_pct, "
                "ROUND(AVG(life_expectancy), 2) AS avg_life_expectancy "
                f"FROM master_health_record{where_sql} LIMIT 10"
            )
            return sql, "Computing summary statistics across matching SA2 regions."

        # 8. Ranking / Top-N / Bottom-N / Filtered listing.
        primary_col, primary_label, worse_high = (
            metrics[0]
            if metrics
            else (
                "avoidable_hospitalisations_per_100k",
                "avoidable hospitalisations per 100,000",
                True,
            )
        )

        wants_asc = bool(
            re.search(
                r"\b(lowest|bottom|least|smallest|youngest|fewest|minimum|min)\b",
                q_lower,
            )
        )
        wants_desc = bool(
            re.search(
                r"\b(highest|top|most|largest|oldest|hottest|maximum|max)\b",
                q_lower,
            )
        )
        wants_worst = bool(re.search(r"\b(worst|most\s+disadvantaged|highest\s+risk|poor(est)?)\b", q_lower))
        wants_best = bool(re.search(r"\b(best|healthiest|least\s+disadvantaged|affluent)\b", q_lower))

        if wants_worst:
            direction = "DESC" if worse_high else "ASC"
        elif wants_best:
            direction = "ASC" if worse_high else "DESC"
        elif wants_asc and not wants_desc:
            direction = "ASC"
        else:
            direction = "DESC"

        where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        select_cols = [
            "sa2_code",
            "sa2_name",
            "state_code",
            "remoteness_category",
            "population_total",
            "seifa_irsd_score",
        ]
        if primary_col not in select_cols:
            select_cols.append(primary_col)
        for extra in ("diabetes_prevalence", "avoidable_hospitalisations_per_100k", "life_expectancy"):
            if extra not in select_cols:
                select_cols.append(extra)

        sql = (
            f"SELECT {', '.join(select_cols)} "
            f"FROM master_health_record{where_sql} "
            f"ORDER BY {primary_col} {direction} NULLS LAST LIMIT {limit}"
        )
        scope = []
        if states:
            scope.append(f"state(s) {', '.join(states)}")
        if remoteness:
            scope.append(f"remoteness {', '.join(remoteness)}")
        scope_text = f" in {' and '.join(scope)}" if scope else " nationally"
        return (
            sql,
            f"Ranking SA2 regions{scope_text} by {primary_label} ({direction}).",
        )

    @staticmethod
    def _extract_sql_from_llm(text: str) -> str:
        fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
        candidate = fenced.group(1) if fenced else text
        return candidate.strip()

    def generate_sql(self, question: str) -> tuple[str, str]:
        """Generate SQL using a configured LLM provider or deterministic fallback."""
        if self.provider.name != "local" and self.provider.is_available():
            try:
                resp = self.provider.generate(
                    prompt=(
                        f"Translate this Australian health geography question into "
                        f"a single read-only SQLite SELECT query:\n{question}"
                    ),
                    system_prompt=self.schema_prompt(),
                    temperature=0.0,
                    max_tokens=300,
                )
                candidate = self._extract_sql_from_llm(resp.content)
                check = validate_readonly_sql(candidate)
                if check.allowed and check.sanitised_input:
                    return (
                        check.sanitised_input,
                        f"Generated via {self.provider.name} ({self.provider.model}).",
                    )
            except Exception:
                # Gracefully fall back to deterministic semantic parser.
                pass

        return self._parse_deterministic_sql(question)

    def execute_sql(self, sql: str, question: str = "") -> SQLQueryResult:
        """Validate and execute a read-only SQL query against the AHGD SQLite DB."""
        validation = validate_readonly_sql(sql)
        if not validation.allowed:
            return SQLQueryResult(
                question=question,
                sql=sql,
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=0.0,
                explanation="SQL query blocked by read-only governance guardrails.",
                blocked=True,
                block_reason=validation.reason,
            )

        safe_sql = validation.sanitised_input or sql
        start = time.perf_counter()
        authorizer = _make_readonly_authorizer(ALLOWED_TABLES, SAFE_SQLITE_FUNCTIONS)
        progress_steps = 0

        def _progress_handler() -> int:
            nonlocal progress_steps
            progress_steps += 1
            return 1 if progress_steps > SQLITE_MAX_PROGRESS_CALLBACKS else 0

        try:
            self.conn.set_authorizer(authorizer)
            self.conn.set_progress_handler(_progress_handler, SQLITE_PROGRESS_INTERVAL)
            cur = self.conn.execute(safe_sql)
            fetched = cur.fetchmany(MAX_SQL_LIMIT)
            columns = [desc[0] for desc in (cur.description or [])]
            rows = [dict(zip(columns, tuple(r))) for r in fetched]
        except sqlite3.Error as exc:
            elapsed = round((time.perf_counter() - start) * 1000.0, 3)
            err_msg = str(exc)
            if "interrupted" in err_msg.lower():
                vm_step_budget = SQLITE_PROGRESS_INTERVAL * SQLITE_MAX_PROGRESS_CALLBACKS
                reason = (
                    f"SQL query aborted: exceeded SQLite VM step budget "
                    f"({vm_step_budget:,} VM ops; possible resource-exhaustion or expensive self-join)."
                )
            elif "not authorized" in err_msg.lower():
                reason = (
                    f"SQL query blocked by SQLite read-only authorizer: {err_msg}"
                )
            else:
                reason = f"SQL execution failed: {err_msg}"
            return SQLQueryResult(
                question=question,
                sql=safe_sql,
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=elapsed,
                explanation=f"SQLite execution blocked: {reason}",
                blocked=True,
                block_reason=reason,
            )
        finally:
            self.conn.set_authorizer(None)
            self.conn.set_progress_handler(None, 0)

        elapsed = round((time.perf_counter() - start) * 1000.0, 3)
        privacy = check_privacy_suppression(rows)
        redacted_rows = privacy.metadata.get("redacted_rows", rows)
        return SQLQueryResult(
            question=question,
            sql=safe_sql,
            columns=columns,
            rows=redacted_rows,
            row_count=len(redacted_rows),
            execution_ms=elapsed,
            explanation="Validated read-only SQL query executed successfully.",
            blocked=False,
            block_reason="",
            privacy_warnings=list(privacy.warnings),
        )

    def query(self, question: str) -> SQLQueryResult:
        """Run prompt safety, NL-to-SQL generation, SQL validation, and execution."""
        safety = check_prompt_safety(question)
        if not safety.allowed:
            return SQLQueryResult(
                question=question,
                sql="",
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=0.0,
                explanation="Request blocked by safety guardrails.",
                blocked=True,
                block_reason=safety.reason,
            )

        sql, explanation = self.generate_sql(safety.sanitised_input or question)
        result = self.execute_sql(sql, question=question)
        if not result.blocked:
            result.explanation = explanation
        return result
