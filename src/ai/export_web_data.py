"""Sync canonical AHGD V3 SA2 data and evaluation artefacts to web & docs.

Exports:
  1. ``web/data/sa2_dataset.json`` — 60-SA2 dataset from ``src/ai/sample_data.py``
     normalised to the exact JSON schema and full ABS ASGS remoteness labels
     expected by ``web/app.js`` and ``web/engine.js``.
  2. ``web/data/eval_results.json`` — live output from ``run_eval_suite()``.
  3. ``docs/ai/EVAL_REPORT.md`` — rendered Markdown governance report from
     ``render_markdown_report()``.

Runnable via ``python3 -m src.ai.export_web_data``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.ai.evals import render_markdown_report, run_eval_suite
from src.ai.sample_data import get_public_records

REPO_ROOT = Path(__file__).resolve().parents[2]

WEB_REMOTENESS_MAP: dict[str, str] = {
    "Major Cities": "Major Cities of Australia",
    "Inner Regional": "Inner Regional Australia",
    "Outer Regional": "Outer Regional Australia",
    "Remote": "Remote Australia",
    "Very Remote": "Very Remote Australia",
}


def build_web_sa2_dataset() -> list[dict[str, Any]]:
    """Return the privacy-masked 60-SA2 dataset formatted for ``web/data/sa2_dataset.json``.

    Uses ``get_public_records()`` so small-cell SA2s (``population_total < 100``,
    such as ``702011056`` Petermann - Simpson) have ``None`` (JSON ``null``) for
    all seven sensitive clinical fields, ``small_cell_suppressed: True``, and
    every exported record carries ``"synthetic": True``.
    """
    records = get_public_records()
    formatted: list[dict[str, Any]] = []
    for rec in records:
        row = dict(rec)
        rem = str(row.get("remoteness_category", ""))
        row["remoteness_category"] = WEB_REMOTENESS_MAP.get(rem, rem)
        row["synthetic"] = True
        formatted.append(row)
    return formatted


def export_all(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Export SA2 dataset, eval results JSON, and Markdown eval report."""
    sa2_path = repo_root / "web" / "data" / "sa2_dataset.json"
    eval_json_path = repo_root / "web" / "data" / "eval_results.json"
    live_eval_json_path = repo_root / "web" / "data" / "live_llm_eval.json"
    eval_md_path = repo_root / "docs" / "ai" / "EVAL_REPORT.md"

    sa2_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.parent.mkdir(parents=True, exist_ok=True)

    web_records = build_web_sa2_dataset()
    sa2_path.write_text(json.dumps(web_records, indent=2) + "\n", encoding="utf-8")

    eval_results = run_eval_suite()
    live_results: dict[str, Any] | None = None
    if live_eval_json_path.exists():
        try:
            live_results = json.loads(live_eval_json_path.read_text(encoding="utf-8"))
            eval_results["live_llm_eval"] = live_results
        except (OSError, json.JSONDecodeError):
            live_results = None

    eval_json_path.write_text(
        json.dumps(eval_results, indent=2) + "\n", encoding="utf-8"
    )

    markdown_report = render_markdown_report(eval_results, live_results=live_results)
    eval_md_path.write_text(markdown_report, encoding="utf-8")

    return {
        "sa2_count": len(web_records),
        "sa2_path": str(sa2_path),
        "eval_json_path": str(eval_json_path),
        "eval_md_path": str(eval_md_path),
        "eval_summary": eval_results["summary"],
    }


def main() -> int:
    outcome = export_all()
    s = outcome["eval_summary"]
    print(f"Exported {outcome['sa2_count']} SA2 records -> {outcome['sa2_path']}")
    print(
        f"Exported eval results ({s['passed']}/{s['total_cases']} passed, "
        f"{s['overall_pass_rate']:.1f}%, core guardrail recall {s['core_guardrail_recall']:.1f}%, "
        f"OOD red-team L1 {s['ood_layer1_recall']:.1f}% -> L1+L2 {s['ood_layer1_plus_2_recall']:.1f}% "
        f"(+{s['ood_recall_lift_pp']:.1f}pp), "
        f"FPR {s['guardrail_false_positive_rate']:.2f}%) -> {outcome['eval_json_path']}"
    )
    print(f"Exported Markdown report -> {outcome['eval_md_path']}")
    return (
        0
        if (
            s["core_guardrail_recall"] == 100.0
            and s["guardrail_false_positive_rate"] == 0.0
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
