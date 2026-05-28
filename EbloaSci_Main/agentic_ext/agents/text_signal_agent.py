from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import read_jsonl, write_json


def _append_extra_site_packages() -> None:
    default_path = "/root/baichuan-env/lib/python3.13/site-packages"
    extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", default_path)
    for raw_path in extra_paths.split(os.pathsep):
        candidate = raw_path.strip()
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.append(candidate)


_append_extra_site_packages()


def _get_llm():
    ebloasci_path = Path(__file__).resolve().parents[2] / "ebloasci_core"
    if str(ebloasci_path) not in sys.path:
        sys.path.append(str(ebloasci_path))
    from utils.llm_utils import create_chat_llm

    return create_chat_llm(
        model=os.getenv("EBLOASCI_LLM_MODEL", "Qwen3-8B"),
        temperature=0.1,
        max_tokens=int(os.getenv("EBLOASCI_TEXT_SIGNAL_MAX_TOKENS", "900")),
    )


class TextSignalAgent:
    """Convert local outbreak evidence text into numeric covariates for forecasting."""

    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(self, evidence_path: str, output_dir: str, data_override: pd.DataFrame | None = None) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        evidence = read_jsonl(evidence_path)
        context_cards = read_jsonl(output_path / "context_cards.jsonl")
        task_df = data_override.copy() if data_override is not None else self._load_task_dataframe()

        timeline = self._build_base_timeline(task_df)
        global_scores = self._global_scores(evidence, context_cards)
        timeline = self._apply_global_scores(timeline, global_scores)
        timeline, event_rows = self._apply_evidence_spikes(timeline, evidence)

        signal_path = output_path / "text_signal_table.csv"
        timeline.to_csv(signal_path, index=False, encoding="utf-8")

        report = {
            "agent_name": "EbloaSci TextSignalAgent",
            "signal_table_path": str(signal_path),
            "global_scores": global_scores,
            "rows": int(len(timeline)),
            "columns": list(timeline.columns),
            "event_rows": event_rows[:12],
            "notes": [
                "Text signals are numeric proxies derived from local evidence, context summaries, and dataset prompts.",
                "These signals are merged into epi_features so EbloaSci baseline models can directly use text-derived outbreak information.",
            ],
        }
        write_json(output_path / "text_signal_report.json", report)
        return report

    def _load_task_dataframe(self) -> pd.DataFrame:
        data_path = Path(str(self.task.get("data_path", "")))
        if not data_path.exists():
            return pd.DataFrame()
        return pd.read_csv(data_path, encoding="utf-8-sig")

    def _build_base_timeline(self, df: pd.DataFrame) -> pd.DataFrame:
        date_column = str(self.task.get("date_column", "date"))
        if date_column in df.columns:
            parsed = pd.to_datetime(df[date_column], errors="coerce")
            if parsed.notna().sum() > 0:
                out = pd.DataFrame({date_column: pd.Series(parsed.to_numpy())})
                out = out.dropna().drop_duplicates().sort_values(date_column).reset_index(drop=True)
                if not out.empty:
                    for col in self._signal_columns():
                        out[col] = 0.0
                    return out

        out = pd.DataFrame({"row_index": np.arange(len(df))})
        for col in self._signal_columns():
            out[col] = 0.0
        return out

    def _signal_columns(self) -> list[str]:
        return [
            "text_public_attention_index",
            "text_intervention_signal",
            "text_reporting_delay_signal",
            "text_healthcare_strain_signal",
            "text_environmental_alert_signal",
            "text_contact_tracing_signal",
            "text_funeral_exposure_signal",
            "text_healthcare_worker_exposure_signal",
            "text_cross_border_mobility_signal",
            "text_ebloa_severity_signal",
        ]

    def _global_scores(self, evidence: list[dict[str, Any]], context_cards: list[dict[str, Any]]) -> dict[str, float]:
        fallback = self._heuristic_global_scores(evidence, context_cards)
        if os.getenv("EBLOASCI_QWEN_TEXT_SIGNAL", "true").lower() not in {"1", "true", "yes", "on"}:
            return fallback

        prompt = f"""
/no_think
You are EbloaSci's text signal agent.
Do not forecast cases.
Convert evidence text into numeric scores between 0 and 1:
- public_attention_index
- intervention_signal
- reporting_delay_signal
- healthcare_strain_signal
- environmental_alert_signal
- contact_tracing_signal
- funeral_exposure_signal
- healthcare_worker_exposure_signal
- cross_border_mobility_signal
- ebloa_severity_signal

Task:
{json.dumps(self.task, ensure_ascii=False, indent=2)}

Context cards:
{json.dumps(context_cards[:2], ensure_ascii=False, indent=2)}

Evidence:
{json.dumps(evidence[:12], ensure_ascii=False, indent=2)}

Fallback heuristic:
{json.dumps(fallback, ensure_ascii=False, indent=2)}

Return valid JSON only with the listed score names.
"""
        try:
            from langchain_core.messages import HumanMessage

            response = _get_llm().invoke([HumanMessage(content=prompt)])
            parsed = json.loads(self._extract_json_object(getattr(response, "content", "{}")))
            return {key: self._clip01(parsed.get(key, fallback.get(key, 0.0))) for key in fallback}
        except Exception:
            return fallback

    def _heuristic_global_scores(self, evidence: list[dict[str, Any]], context_cards: list[dict[str, Any]]) -> dict[str, float]:
        corpus_parts: list[str] = []
        for row in evidence:
            corpus_parts.extend([str(row.get("title", "")), str(row.get("content", "")), str(row.get("notes", ""))])
        for row in context_cards:
            corpus_parts.extend([str(row.get("context_summary", "")), str(row.get("model_context_text", ""))])
        corpus = " ".join(corpus_parts).lower()
        return {
            "public_attention_index": self._keyword_score(corpus, ["outbreak", "alert", "news", "concern", "public", "emergency"]),
            "intervention_signal": self._keyword_score(corpus, ["intervention", "screening", "isolation", "control", "vaccination", "risk communication", "closure", "safe burial"]),
            "reporting_delay_signal": self._keyword_score(corpus, ["delay", "backlog", "underreport", "lag", "late report", "reclassification"]),
            "healthcare_strain_signal": self._keyword_score(corpus, ["hospital", "clinic", "capacity", "overwhelm", "shortage", "icu", "bed", "healthcare"]),
            "environmental_alert_signal": self._keyword_score(corpus, ["rain", "humidity", "temperature", "weather", "flood", "environment", "forest", "wildlife"]),
            "contact_tracing_signal": self._keyword_score(corpus, ["contact tracing", "contact list", "follow-up", "surveillance", "case investigation", "monitoring"]),
            "funeral_exposure_signal": self._keyword_score(corpus, ["funeral", "burial", "mourning", "body", "corpse", "safe burial", "unsafe burial"]),
            "healthcare_worker_exposure_signal": self._keyword_score(corpus, ["healthcare worker", "nurse", "clinic", "hospital exposure", "ppe", "infection prevention"]),
            "cross_border_mobility_signal": self._keyword_score(corpus, ["border", "cross-border", "travel", "mobility", "checkpoint", "migration", "market"]),
            "ebloa_severity_signal": self._keyword_score(corpus, ["death", "fatal", "hemorrhagic", "severe", "case fatality", "isolation", "treatment center"]),
        }

    def _apply_global_scores(self, timeline: pd.DataFrame, scores: dict[str, float]) -> pd.DataFrame:
        out = timeline.copy()
        if out.empty:
            return out
        for col in self._signal_columns():
            score_key = col.removeprefix("text_")
            out[col] = float(scores.get(score_key, 0.0))
        return out

    def _apply_evidence_spikes(self, timeline: pd.DataFrame, evidence: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        out = timeline.copy()
        if out.empty:
            return out, []

        date_column = str(self.task.get("date_column", "date"))
        has_date = date_column in out.columns
        event_rows: list[dict[str, Any]] = []
        for row in evidence:
            spike = self._heuristic_global_scores([row], [])
            event_date = self._parse_date(str(row.get("date", "")))
            event_rows.append({"source_id": row.get("source_id"), "date": str(row.get("date", "")), **spike})
            if has_date and event_date is not None:
                match_index = out.index[out[date_column] == event_date]
                if len(match_index) == 0:
                    continue
                start_idx = int(match_index[0])
            else:
                start_idx = max(0, len(out) - 1)

            for offset, factor in enumerate(np.array([1.0, 0.6, 0.35], dtype=float)):
                idx = start_idx + offset
                if idx >= len(out):
                    break
                for col in self._signal_columns():
                    score_key = col.removeprefix("text_")
                    out.loc[idx, col] = self._clip01(out.loc[idx, col] + spike.get(score_key, 0.0) * factor)
        return out, event_rows

    def _keyword_score(self, text: str, keywords: list[str]) -> float:
        hits = sum(1 for keyword in keywords if keyword in text)
        return self._clip01(hits / max(2, len(keywords) / 2))

    def _parse_date(self, value: str):
        if not value:
            return None
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            return None
        return parsed

    def _clip01(self, value: Any) -> float:
        try:
            return float(np.clip(float(value), 0.0, 1.0))
        except Exception:
            return 0.0

    def _extract_json_object(self, content: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            return match.group(0)
        return cleaned
