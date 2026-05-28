from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_ext.tools.config_utils import load_yaml
from agentic_ext.tools.evidence_schema import Evidence, utc_now_iso, write_json, write_jsonl


class CollectorAgent:
    def __init__(self, config_path: str | None = None, mode: str | None = None, allow_network: bool | None = None):
        config = load_yaml(config_path) if config_path else {}
        collector_cfg = config.get("collector", config)
        self.mode = mode or collector_cfg.get("mode", "offline")
        self.allow_network = bool(allow_network) if allow_network is not None else bool(collector_cfg.get("allow_network", False))

    def run(self, manifest_path: str, output_dir: str) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        evidence_rows: list[dict[str, Any]] = []
        warnings: list[str] = []

        rows = self._read_manifest(manifest_path)
        for row in rows:
            source_mode = (row.get("mode") or "offline").lower()
            if self.mode == "offline" and source_mode not in {"offline", "local"}:
                warnings.append(f"{row.get('source_id')}: skipped non-local source in offline mode")
                continue

            file_path = (row.get("file_path") or "").strip()
            url = (row.get("url") or "").strip()
            if file_path:
                evidence, row_warnings = self._load_local(row, file_path)
                warnings.extend(row_warnings)
                evidence_rows.extend(evidence)
            elif url and self.allow_network:
                warnings.append(f"{row.get('source_id')}: online fetching is reserved for future use")
            elif url:
                warnings.append(f"{row.get('source_id')}: network disabled, skipped URL source")
            else:
                warnings.append(f"{row.get('source_id')}: no file_path or url")

        write_jsonl(output_path / "evidence_store.jsonl", evidence_rows)
        report = {
            "total_sources": len(rows),
            "loaded_sources": len(evidence_rows),
            "skipped_sources": max(0, len(rows) - len(evidence_rows)),
            "failed_sources": 0,
            "source_type_counts": dict(Counter(row.get("source_type", "unknown") for row in evidence_rows)),
            "reliability_counts": dict(Counter(row.get("reliability", "unknown") for row in evidence_rows)),
            "task_domain_counts": dict(Counter(row.get("task_domain", "unknown") for row in evidence_rows)),
            "warnings": warnings,
        }
        write_json(output_path / "collector_report.json", report)
        return report

    def _read_manifest(self, manifest_path: str) -> list[dict[str, str]]:
        path = Path(manifest_path)
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def _load_local(self, row: dict[str, str], file_path: str) -> tuple[list[dict[str, Any]], list[str]]:
        warnings = []
        path = Path(file_path)
        if not path.exists():
            return [], [f"{row.get('source_id')}: file not found -> {file_path}"]

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            content = f"PDF metadata only. file={path.name}, size_bytes={path.stat().st_size}. OCR not implemented."
            warnings.append(f"{row.get('source_id')}: PDF OCR not implemented")
        elif suffix == ".csv":
            content = self._csv_preview(path)
        elif suffix == ".json":
            content = json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False, indent=2)[:8000]
        elif suffix in {".html", ".htm"}:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            content = re.sub(r"<[^>]+>", " ", raw)
            content = re.sub(r"\s+", " ", content).strip()
        else:
            content = path.read_text(encoding="utf-8", errors="ignore")[:12000]

        evidence = Evidence(
            source_id=row.get("source_id", ""),
            task_domain=row.get("task_domain", "public_health"),
            task_name=row.get("task_name", "infectious_disease_forecasting"),
            source_type=row.get("source_type", "local_note"),
            region=row.get("region", ""),
            date=row.get("date", ""),
            title=row.get("title", path.name),
            content=content,
            reliability=row.get("reliability", "unknown"),
            file_path=str(path),
            url=row.get("url", ""),
            collector_mode=self.mode,
            collected_at=utc_now_iso(),
            notes=row.get("notes", ""),
        )
        return [evidence.to_dict()], warnings

    def _csv_preview(self, path: Path, limit: int = 8) -> str:
        rows = []
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.reader(handle)
            for idx, row in enumerate(reader):
                rows.append(",".join(row))
                if idx >= limit:
                    break
        return f"CSV preview from {path.name}:\n" + "\n".join(rows)
