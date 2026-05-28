from __future__ import annotations

import csv
import html
import json
import re
import shutil
import subprocess
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np


STANDARD_COLUMNS = [
    "date",
    "day_index",
    "new_cases",
    "cumulative_cases",
    "active_cases",
    "deaths",
    "intervention_index",
    "mobility_index",
    "contact_tracing_index",
    "healthcare_strain_index",
    "funeral_exposure_index",
    "cross_border_mobility_index",
    "location",
    "source_note",
    "is_imputed",
    "population_total",
    "data_quality_flag",
]


class CaseCuratorAgent:
    """Normalize messy outbreak documents into EbloaSci daily case tables."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".html", ".htm", ".docx", ".pdf"}

    DATE_PATTERNS = [
        r"\b(?P<date>\d{4}[-/]\d{1,2}[-/]\d{1,2})\b",
        r"\b(?P<date>\d{1,2}[-/]\d{1,2}[-/]\d{4})\b",
        r"\b(?P<date>\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b",
        r"\b(?P<date>(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
    ]

    CASE_TERMS = "|".join(
        [
            "case",
            "cases",
            "confirmed cases",
            "suspected cases",
            "probable cases",
            "cas",
            "casos",
            "caso",
            "nouveaux cas",
            "\u75c5\u4f8b",
            "\u65b0\u589e\u75c5\u4f8b",
        ]
    )
    CUMULATIVE_TERMS = "|".join(
        ["cumulative", "cumulated", "total", "total cases", "\u7d2f\u8ba1", "\u7d2f\u8ba1\u75c5\u4f8b"]
    )
    DEATH_TERMS = "|".join(["death", "deaths", "deces", "deces", "morts", "\u6b7b\u4ea1"])

    CASE_PATTERNS = [
        rf"(?P<num>\d+(?:\.\d+)?)\s*(?:new\s+)?(?:confirmed\s+|probable\s+|suspected\s+)?(?:{CASE_TERMS})",
        rf"(?:{CASE_TERMS})[^\d]{{0,24}}(?P<num>\d+(?:\.\d+)?)",
    ]

    CUMULATIVE_PATTERNS = [
        rf"(?:{CUMULATIVE_TERMS})[^\d]{{0,24}}(?P<num>\d+(?:\.\d+)?)",
        rf"(?P<num>\d+(?:\.\d+)?)\s*(?:{CUMULATIVE_TERMS})\s*(?:case|cases)?",
    ]

    DEATH_PATTERNS = [
        rf"(?P<num>\d+(?:\.\d+)?)\s*(?:{DEATH_TERMS})",
        rf"(?:{DEATH_TERMS})[^\d]{{0,24}}(?P<num>\d+(?:\.\d+)?)",
    ]

    LOCATION_PATTERNS = [
        r"(?:in|at|from|a|en|province|district|location|localisation|region)\s*[:\uFF1A]?\s+(?P<loc>[A-Z][A-Za-z\u00C0-\u024F0-9'()\- ]{2,80})",
        r"(?:\u5730\u70b9|\u5730\u533a|\u7701|\u533a\u57df)\s*[:\uFF1A]?\s*(?P<loc>[\u4e00-\u9fffA-Za-z0-9'()\- ]{2,80})",
    ]

    def __init__(self, default_location: str = "unknown", population_total: float | None = None) -> None:
        self.default_location = default_location
        self.population_total = population_total

    def run(
        self,
        input_path: str,
        output_dir: str,
        dataset_name: str = "curated_outbreak",
    ) -> dict[str, Any]:
        source_path = Path(input_path)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        files = self._collect_files(source_path)
        warnings: list[str] = []
        extracted_records: list[dict[str, Any]] = []
        for file_path in files:
            if file_path.suffix.lower() == ".csv":
                structured_records, structured_warnings = self._extract_structured_csv_records(file_path)
                warnings.extend(structured_warnings)
                if structured_records:
                    extracted_records.extend(structured_records)
                    continue
            text, file_warnings = self._extract_text(file_path)
            warnings.extend(file_warnings)
            if not text.strip():
                warnings.append(f"No text extracted from {file_path}")
                continue
            extracted_records.extend(self._extract_records(text, file_path))

        rows = self._records_to_daily_rows(extracted_records)
        quality_flags = self._annotate_daily_row_quality(rows)
        data_path = output_path / "data.csv"
        with data_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=STANDARD_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

        quality_path = output_path / "data_quality_flags.csv"
        self._write_data_quality_flags(quality_path, quality_flags)

        raw_path = output_path / "case_curator_raw_records.jsonl"
        with raw_path.open("w", encoding="utf-8") as handle:
            for record in extracted_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        prompt_path = output_path / "dataset_prompt.md"
        prompt_path.write_text(self._dataset_prompt(dataset_name), encoding="utf-8")

        task_config_path = output_path / "task_config.yaml"
        task_config_path.write_text(self._task_config(dataset_name, data_path, prompt_path), encoding="utf-8")

        manifest_path = output_path / "sources_manifest.csv"
        self._write_manifest(manifest_path, dataset_name, data_path, prompt_path, files)

        report = {
            "agent_name": "CaseCuratorAgent",
            "input_path": str(source_path),
            "output_dir": str(output_path),
            "source_files": [str(path) for path in files],
            "raw_record_count": len(extracted_records),
            "daily_row_count": len(rows),
            "data_path": str(data_path),
            "task_config_path": str(task_config_path),
            "manifest_path": str(manifest_path),
            "dataset_prompt_path": str(prompt_path),
            "data_quality_flags_path": str(quality_path),
            "quality_flag_count": len(quality_flags),
            "warnings": warnings,
        }
        (output_path / "case_curator_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    def _collect_files(self, source_path: Path) -> list[Path]:
        if source_path.is_file():
            return [source_path] if source_path.suffix.lower() in self.SUPPORTED_EXTENSIONS else []
        if source_path.is_dir():
            return sorted(path for path in source_path.rglob("*") if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS)
        return []

    def _extract_text(self, path: Path) -> tuple[str, list[str]]:
        suffix = path.suffix.lower()
        warnings: list[str] = []
        try:
            if suffix in {".txt", ".md"}:
                return path.read_text(encoding="utf-8-sig", errors="ignore"), warnings
            if suffix in {".html", ".htm"}:
                raw = path.read_text(encoding="utf-8-sig", errors="ignore")
                return self._strip_html(raw), warnings
            if suffix == ".json":
                payload = json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"))
                return json.dumps(payload, ensure_ascii=False, indent=2), warnings
            if suffix == ".csv":
                return self._csv_to_text(path), warnings
            if suffix == ".docx":
                return self._docx_to_text(path), warnings
            if suffix == ".pdf":
                return self._pdf_to_text(path, warnings), warnings
        except Exception as exc:
            warnings.append(f"Failed to read {path}: {exc}")
        return "", warnings

    def _strip_html(self, raw: str) -> str:
        text = re.sub(r"(?is)<script.*?</script>|<style.*?</style>", " ", raw)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        return html.unescape(re.sub(r"\s+", " ", text))

    def _csv_to_text(self, path: Path) -> str:
        rows = []
        with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                for idx, row in enumerate(reader):
                    if idx >= 5000:
                        break
                    rows.append(" | ".join(f"{key}: {value}" for key, value in row.items()))
                return "\n".join(rows)
        return path.read_text(encoding="utf-8-sig", errors="ignore")

    def _extract_structured_csv_records(self, path: Path) -> tuple[list[dict[str, Any]], list[str]]:
        warnings: list[str] = []
        try:
            with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    return [], []
                columns = {self._normalize_column(name): name for name in reader.fieldnames}
                date_col = self._pick_column(columns, ["date", "observation_date", "report_date"])
                new_col = self._pick_column(
                    columns,
                    [
                        "new_cases",
                        "daily_cases",
                        "incident_cases",
                        "incidence",
                        "reported_new_cases",
                        "confirmed_new_cases",
                        "cases_new",
                        "cases",
                        "value",
                    ],
                )
                cumulative_col = self._pick_column(
                    columns,
                    [
                        "cumulative_cases",
                        "total_cases",
                        "cases_cumulative",
                        "cumulative_confirmed",
                        "total_confirmed",
                    ],
                )
                deaths_col = self._pick_column(columns, ["deaths", "new_deaths", "total_deaths", "cumulative_deaths"])
                location_col = self._pick_column(columns, ["location", "region", "province", "district", "area"])
                note_col = self._pick_column(columns, ["source_note", "notes", "note", "title"])
                if not date_col or not any([new_col, cumulative_col, deaths_col]):
                    return [], []
                records: list[dict[str, Any]] = []
                for row in reader:
                    date = self._parse_date(str(row.get(date_col, "")))
                    if not date:
                        continue
                    new_cases = self._parse_float(row.get(new_col, "")) if new_col else None
                    cumulative = self._parse_float(row.get(cumulative_col, "")) if cumulative_col else None
                    deaths = self._parse_float(row.get(deaths_col, "")) if deaths_col else None
                    if new_cases is None and cumulative is None and deaths is None:
                        continue
                    records.append(
                        {
                            "date": date,
                            "new_cases": new_cases,
                            "cumulative_cases": cumulative,
                            "deaths": deaths,
                            "location": str(row.get(location_col, "")).strip() if location_col else self.default_location,
                            "source_note": str(row.get(note_col, "")).strip()[:280] if note_col else self._row_snapshot(row),
                            "source_file": str(path),
                            "structured_source": True,
                        }
                    )
                return records, warnings
        except Exception as exc:
            warnings.append(f"Structured CSV parsing failed for {path}: {exc}")
            return [], warnings

    def _normalize_column(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")

    def _pick_column(self, columns: dict[str, str], candidates: list[str]) -> str | None:
        for candidate in candidates:
            if candidate in columns:
                return columns[candidate]
        return None

    def _parse_float(self, value: Any) -> float | None:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
            return None
        text = text.replace(",", "")
        if re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", text):
            return None
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            return None
        try:
            return float(text)
        except Exception:
            return None

    def _row_snapshot(self, row: dict[str, Any]) -> str:
        return " | ".join(f"{key}: {value}" for key, value in row.items() if str(value).strip())[:280]

    def _docx_to_text(self, path: Path) -> str:
        with zipfile.ZipFile(path) as archive:
            xml_bytes = archive.read("word/document.xml")
        root = ElementTree.fromstring(xml_bytes)
        namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        chunks = [node.text or "" for node in root.findall(".//w:t", namespace)]
        return "\n".join(chunks)

    def _pdf_to_text(self, path: Path, warnings: list[str]) -> str:
        extraction_warnings: list[str] = []
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            if text:
                return text
            extraction_warnings.append("pypdf returned empty text")
        except Exception as exc:
            extraction_warnings.append(f"pypdf failed: {exc}")

        text = self._pdf_to_text_with_command(path, warnings)
        if text.strip():
            if extraction_warnings:
                warnings.append(f"PDF Python extraction fallback used for {path}: {'; '.join(extraction_warnings)}")
            return text

        warnings.append(
            f"PDF text extraction skipped for {path}: {'; '.join(extraction_warnings)}. "
            "Install pypdf, provide pdftotext/mutool in the active environment, or provide OCR/text snapshots."
        )
        return ""

    def _pdf_to_text_with_command(self, path: Path, warnings: list[str]) -> str:
        pdftotext = shutil.which("pdftotext")
        if pdftotext:
            try:
                result = subprocess.run(
                    [pdftotext, "-layout", "-enc", "UTF-8", str(path), "-"],
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=60,
                )
                if result.stdout.strip():
                    return result.stdout
                if result.stderr.strip():
                    warnings.append(f"pdftotext produced no text for {path}: {result.stderr.strip()[:240]}")
            except Exception as exc:
                warnings.append(f"pdftotext failed for {path}: {exc}")

        mutool = shutil.which("mutool")
        if mutool:
            try:
                result = subprocess.run(
                    [mutool, "draw", "-F", "txt", "-o", "-", str(path)],
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=60,
                )
                if result.stdout.strip():
                    return result.stdout
                if result.stderr.strip():
                    warnings.append(f"mutool produced no text for {path}: {result.stderr.strip()[:240]}")
            except Exception as exc:
                warnings.append(f"mutool failed for {path}: {exc}")

        return ""

    def _extract_records(self, text: str, source_path: Path) -> list[dict[str, Any]]:
        records = []
        for segment in self._segments(text):
            date = self._extract_date(segment)
            if not date:
                continue
            new_cases = self._extract_number(segment, self.CASE_PATTERNS)
            cumulative = self._extract_number(segment, self.CUMULATIVE_PATTERNS)
            deaths = self._extract_number(segment, self.DEATH_PATTERNS)
            if new_cases is None and cumulative is None and deaths is None:
                continue
            records.append(
                {
                    "date": date,
                    "new_cases": new_cases,
                    "cumulative_cases": cumulative,
                    "deaths": deaths,
                    "location": self._extract_location(segment) or self.default_location,
                    "source_note": self._clean_note(segment),
                    "source_file": str(source_path),
                }
            )
        return records

    def _segments(self, text: str) -> list[str]:
        normalized = text.replace("\r", "\n")
        rough = re.split(r"(?<=[\u3002.!?])\s+|\n+|\s{2,}", normalized)
        segments = [part.strip() for part in rough if part.strip()]
        if len(segments) <= 1:
            normalized = re.sub(r"\s+", " ", normalized)
            segments = [part.strip() for part in re.split(r"(?=\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b)", normalized) if part.strip()]
        return segments

    def _extract_date(self, segment: str) -> str | None:
        for pattern in self.DATE_PATTERNS:
            match = re.search(pattern, segment, flags=re.IGNORECASE)
            if not match:
                continue
            parsed = self._parse_date(match.group("date"))
            if parsed:
                return parsed
        return None

    def _parse_date(self, raw: str) -> str | None:
        cleaned = raw.strip().replace("/", "-").replace(",", "")
        formats = ["%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y"]
        for fmt in formats:
            try:
                return datetime.strptime(cleaned, fmt).date().isoformat()
            except ValueError:
                continue
        return None

    def _extract_number(self, segment: str, patterns: list[str]) -> float | None:
        for pattern in patterns:
            match = re.search(pattern, segment, flags=re.IGNORECASE)
            if match:
                try:
                    return float(match.group("num"))
                except Exception:
                    return None
        return None

    def _extract_location(self, segment: str) -> str | None:
        for pattern in self.LOCATION_PATTERNS:
            match = re.search(pattern, segment)
            if match:
                loc = re.sub(r"\s+", " ", match.group("loc")).strip(" .,:;")
                if len(loc) > 2:
                    return loc[:80]
        return None

    def _clean_note(self, segment: str) -> str:
        return re.sub(r"\s+", " ", segment).strip()[:280]

    def _records_to_daily_rows(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            grouped[record["date"]].append(record)
        rows = []
        cumulative = 0.0
        last_deaths = 0.0
        for idx, date in enumerate(sorted(grouped)):
            day_records = grouped[date]
            new_cases_values = [record["new_cases"] for record in day_records if record.get("new_cases") is not None]
            cumulative_values = [record["cumulative_cases"] for record in day_records if record.get("cumulative_cases") is not None]
            death_values = [record["deaths"] for record in day_records if record.get("deaths") is not None]

            if new_cases_values:
                new_cases = float(max(new_cases_values))
            elif cumulative_values:
                next_cumulative = float(max(cumulative_values))
                new_cases = max(0.0, next_cumulative - cumulative)
            else:
                new_cases = 0.0

            cumulative = float(max(cumulative + new_cases, max(cumulative_values) if cumulative_values else cumulative + new_cases))
            last_deaths = float(max(last_deaths, max(death_values) if death_values else last_deaths))
            locations = [record.get("location") for record in day_records if record.get("location")]
            notes = [record.get("source_note", "") for record in day_records if record.get("source_note")]
            rows.append(
                {
                    "date": date,
                    "day_index": idx,
                    "new_cases": round(new_cases, 3),
                    "cumulative_cases": round(cumulative, 3),
                    "active_cases": max(0.0, round(cumulative - last_deaths, 3)),
                    "deaths": round(last_deaths, 3),
                    "intervention_index": 0.0,
                    "mobility_index": 0.0,
                    "contact_tracing_index": 0.0,
                    "healthcare_strain_index": 0.0,
                    "funeral_exposure_index": 0.0,
                    "cross_border_mobility_index": 0.0,
                    "location": locations[0] if locations else self.default_location,
                    "source_note": " | ".join(notes)[:500],
                    "is_imputed": False,
                    "population_total": self.population_total if self.population_total is not None else "",
                    "data_quality_flag": "",
                }
            )
        return rows

    def _annotate_daily_row_quality(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        values = [float(row.get("new_cases", 0.0) or 0.0) for row in rows]
        positive = [value for value in values if value > 0]
        if not positive:
            return []
        median = float(np.median(positive))
        mad = float(np.median([abs(value - median) for value in positive]))
        robust_scale = max(1.4826 * mad, 1.0)
        q25, q75 = float(np.percentile(positive, 25)), float(np.percentile(positive, 75))
        iqr = max(q75 - q25, 1.0)
        upper_iqr = q75 + 3.0 * iqr
        flags: list[dict[str, Any]] = []
        for row in rows:
            value = float(row.get("new_cases", 0.0) or 0.0)
            reasons: list[str] = []
            robust_z = abs(value - median) / robust_scale
            if value >= upper_iqr and robust_z >= 4.0:
                reasons.append("possible_outlier_or_cumulative_misparse")
            if value >= 1000 and value >= max(5.0 * median, 100.0):
                reasons.append("large_daily_value_requires_source_review")
            flag = ";".join(dict.fromkeys(reasons))
            row["data_quality_flag"] = flag
            if flag:
                flags.append(
                    {
                        "date": row.get("date", ""),
                        "new_cases": value,
                        "cumulative_cases": row.get("cumulative_cases", ""),
                        "location": row.get("location", ""),
                        "data_quality_flag": flag,
                        "source_note": row.get("source_note", ""),
                        "action": "retained_in_data_not_modified_review_before_substantive_use",
                    }
                )
        return flags

    def _write_data_quality_flags(self, path: Path, flags: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            fieldnames = ["date", "new_cases", "cumulative_cases", "location", "data_quality_flag", "source_note", "action"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flags)

    def _dataset_prompt(self, dataset_name: str) -> str:
        return f"""# EbloaSci Curated Dataset Prompt: {dataset_name}

This dataset was generated by CaseCuratorAgent from messy local outbreak documents. The target is `new_cases`, a non-negative daily incident case count. The table preserves source notes and location strings so analysts can trace extracted values back to the original documents.

Review `case_curator_report.json` and `case_curator_raw_records.jsonl` before using the dataset for substantive analysis.
"""

    def _task_config(self, dataset_name: str, data_path: Path, prompt_path: Path) -> str:
        return f"""task:
  agent_name: EbloaSci
  task_domain: public_health
  task_name: {dataset_name}_forecasting
  disease: "Ebola virus disease"
  pathogen: "Ebolavirus"
  disease_profile: ebloa
  target_column: new_cases
  date_column: date
  region: "{self.default_location}"
  horizon: 30
  lookback: 14
  non_negative_target: true
  risk_threshold: 5
  data_path: {data_path.as_posix()}
  dataset_prompt_path: {prompt_path.as_posix()}
  dataset_description: "CaseCuratorAgent-normalized outbreak surveillance dataset."
  report_disclaimer: "Research support only. Not a substitute for clinical judgment, official surveillance, clinical triage, outbreak response, or public-health decision-making."
"""

    def _write_manifest(self, path: Path, dataset_name: str, data_path: Path, prompt_path: Path, source_files: list[Path]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["source_id", "task_domain", "task_name", "source_type", "region", "date", "title", "file_path", "url", "reliability", "mode", "notes"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "source_id": f"{dataset_name}_data",
                    "task_domain": "public_health",
                    "task_name": f"{dataset_name}_forecasting",
                    "source_type": "structured_csv",
                    "region": self.default_location,
                    "date": "",
                    "title": f"{dataset_name} curated case table",
                    "file_path": data_path.as_posix(),
                    "url": "",
                    "reliability": "medium",
                    "mode": "offline",
                    "notes": "Standardized daily case table generated from local documents.",
                }
            )
            writer.writerow(
                {
                    "source_id": f"{dataset_name}_prompt",
                    "task_domain": "public_health",
                    "task_name": f"{dataset_name}_forecasting",
                    "source_type": "dataset_prompt",
                    "region": self.default_location,
                    "date": "",
                    "title": f"{dataset_name} dataset prompt",
                    "file_path": prompt_path.as_posix(),
                    "url": "",
                    "reliability": "medium",
                    "mode": "offline",
                    "notes": "Human-readable interpretation prompt generated by CaseCuratorAgent.",
                }
            )
            for idx, source_file in enumerate(source_files, start=1):
                writer.writerow(
                    {
                        "source_id": f"{dataset_name}_source_{idx:03d}",
                        "task_domain": "public_health",
                        "task_name": f"{dataset_name}_forecasting",
                        "source_type": "local_note",
                        "region": self.default_location,
                        "date": "",
                        "title": source_file.name,
                        "file_path": source_file.as_posix(),
                        "url": "",
                        "reliability": "medium",
                        "mode": "offline",
                        "notes": "Original local source consumed by CaseCuratorAgent.",
                    }
                )
