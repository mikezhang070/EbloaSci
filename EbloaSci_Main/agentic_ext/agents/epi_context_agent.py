from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

def _append_extra_site_packages() -> None:
    default_path = "/root/baichuan-env/lib/python3.13/site-packages"
    extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", default_path)
    for raw_path in extra_paths.split(os.pathsep):
        candidate = raw_path.strip()
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.append(candidate)


_append_extra_site_packages()

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import read_jsonl, write_jsonl


def _get_llm():
    ebloasci_path = Path(__file__).resolve().parents[2] / "ebloasci_core"
    if str(ebloasci_path) not in sys.path:
        sys.path.append(str(ebloasci_path))
    from utils.llm_utils import create_chat_llm

    return create_chat_llm(
        model=os.getenv("EBLOASCI_LLM_MODEL", "Qwen3-8B"),
        temperature=0.1,
        max_tokens=int(os.getenv("EBLOASCI_EPI_CONTEXT_MAX_TOKENS", "900")),
    )


class EpiContextAgent:
    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(self, evidence_path: str, output_dir: str) -> list[dict[str, Any]]:
        evidence = read_jsonl(evidence_path)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        card = self._build_card(evidence)
        write_jsonl(output_path / "context_cards.jsonl", [card])
        return [card]

    def _build_card(self, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        base = {
            "task_domain": self.task.get("task_domain", "public_health"),
            "task_name": self.task.get("task_name", "infectious_disease_forecasting"),
            "region": self.task.get("region", "unknown"),
            "window_start": "",
            "window_end": "",
            "context_summary": "",
            "key_events": [],
            "risk_or_event_scores": {},
            "evidence_ids": [row.get("source_id") for row in evidence],
            "uncertainty_notes": [],
            "model_context_text": "",
            "environmental_risk": 0.0,
            "intervention_strength": 0.0,
            "reporting_delay_risk": 0.0,
            "exposure_risk": 0.0,
        }
        dataset_prompt = self._read_dataset_prompt()
        if dataset_prompt:
            base["uncertainty_notes"].append("Dataset prompt loaded from task_config.dataset_prompt_path.")

        if not evidence:
            base["context_summary"] = "No external evidence was collected; forecast interpretation should rely on time-series data only."
            base["uncertainty_notes"].append("Evidence store is empty.")
            base["model_context_text"] = base["context_summary"]
            return base

        if os.getenv("EBLOASCI_QWEN_EPI_CONTEXT", "true").lower() in {"1", "true", "yes", "on"}:
            prompt = f"""
/no_think
You are an epidemiological context agent. Summarize the evidence for an infectious disease forecasting task.
Do not forecast case counts. Convert evidence into context useful for downstream model interpretation.

Task:
{json.dumps(self.task, ensure_ascii=False, indent=2)}

Evidence:
{json.dumps(evidence[:12], ensure_ascii=False, indent=2)}

Dataset prompt:
{dataset_prompt}

Return valid JSON only using these fields:
{{
  "context_summary": "short paragraph",
  "key_events": ["event"],
  "risk_or_event_scores": {{"environmental_risk": 0-1, "intervention_strength": 0-1, "reporting_delay_risk": 0-1, "exposure_risk": 0-1}},
  "uncertainty_notes": ["note"],
  "model_context_text": "compact text for forecasting model report"
}}
"""
            try:
                from langchain_core.messages import HumanMessage

                response = _get_llm().invoke([HumanMessage(content=prompt)])
                parsed = json.loads(self._extract_json_object(getattr(response, "content", "{}")))
                base.update({k: parsed.get(k, base.get(k)) for k in ["context_summary", "key_events", "risk_or_event_scores", "uncertainty_notes", "model_context_text"]})
                scores = parsed.get("risk_or_event_scores", {})
                base["environmental_risk"] = float(scores.get("environmental_risk", 0.0))
                base["intervention_strength"] = float(scores.get("intervention_strength", 0.0))
                base["reporting_delay_risk"] = float(scores.get("reporting_delay_risk", 0.0))
                base["exposure_risk"] = float(scores.get("exposure_risk", 0.0))
                return base
            except Exception as exc:
                base["uncertainty_notes"].append(f"Qwen context generation failed: {exc}")

        titles = [row.get("title", "") for row in evidence if row.get("title")]
        base["context_summary"] = "Collected local public-health evidence: " + "; ".join(titles[:5])
        base["key_events"] = titles[:5]
        base["model_context_text"] = base["context_summary"]
        return base

    def _read_dataset_prompt(self) -> str:
        prompt_path = self.task.get("dataset_prompt_path")
        if not prompt_path:
            return ""
        path = Path(str(prompt_path))
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")[:6000]

    def _extract_json_object(self, content: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            return match.group(0)
        return cleaned
