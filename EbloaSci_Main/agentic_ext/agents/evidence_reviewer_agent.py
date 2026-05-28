from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import read_jsonl, write_json


class EvidenceReviewerAgent:
    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(self, output_dir: str) -> dict[str, Any]:
        output_path = Path(output_dir)
        warnings = []
        errors = []

        evidence = read_jsonl(output_path / "evidence_store.jsonl")
        contexts = read_jsonl(output_path / "context_cards.jsonl")
        if not evidence:
            warnings.append("No evidence records are available.")
        low_rel = [row.get("source_id") for row in evidence if row.get("reliability", "").lower() in {"low", "unknown", ""}]
        if low_rel:
            warnings.append(f"Low or unknown reliability evidence: {low_rel[:10]}")

        risk_path = output_path / "forecast_risk_table.csv"
        if risk_path.exists():
            with risk_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    value = float(row.get("point_forecast", 0))
                    if self.task.get("non_negative_target", True) and value < 0:
                        errors.append(f"Negative forecast at step {row.get('step')}")
        else:
            warnings.append("forecast_risk_table.csv is missing.")

        if contexts:
            for context in contexts:
                if not context.get("evidence_ids"):
                    warnings.append("Context card has no evidence IDs.")

        report = {"warnings": warnings, "errors": errors, "passed": not errors}
        write_json(output_path / "evidence_review_report.json", report)
        return report
