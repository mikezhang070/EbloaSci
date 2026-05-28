from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
import re

def _append_extra_site_packages() -> None:
    default_path = "/root/baichuan-env/lib/python3.13/site-packages"
    extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", default_path)
    for raw_path in extra_paths.split(os.pathsep):
        candidate = raw_path.strip()
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.append(candidate)


_append_extra_site_packages()

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import read_jsonl


def _get_llm():
    ebloasci_path = Path(__file__).resolve().parents[2] / "ebloasci_core"
    if str(ebloasci_path) not in sys.path:
        sys.path.append(str(ebloasci_path))
    from utils.llm_utils import create_chat_llm

    return create_chat_llm(
        model=os.getenv("EBLOASCI_LLM_MODEL", "Qwen3-8B"),
        temperature=0.1,
        max_tokens=int(os.getenv("EBLOASCI_MEDICAL_REPORT_MAX_TOKENS", "1800")),
    )


class MedicalReportAgent:
    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(self, output_dir: str) -> str:
        output_path = Path(output_dir)
        payload = {
            "task": self.task,
            "dataset_prompt": self._read_dataset_prompt(),
            "collector_report": self._read_json(output_path / "collector_report.json"),
            "context_cards": read_jsonl(output_path / "context_cards.jsonl"),
            "text_signal_report": self._read_json(output_path / "text_signal_report.json"),
            "model_strategy_report": self._read_json(output_path / "model_strategy_report.json"),
            "forecast_backend_report": self._read_json(output_path / "forecast_backend_report.json"),
            "backend_comparison_report": self._read_json(output_path / "backend_comparison_report.json"),
            "ebloasci_analysis_report": self._read_json(output_path / "ebloasci_analysis_report.json"),
            "ebloasci_forecast_report": self._read_json(output_path / "ebloasci_forecast_report.json"),
            "ebloasci_validation_report": self._read_json(output_path / "ebloasci_validation_report.json"),
            "forecast_model_report": self._read_json(output_path / "forecast_model_report.json"),
            "calibration_report": self._read_json(output_path / "calibration_report.json"),
            "forecast_table_summary": self._read_json(output_path / "forecast_table_summary.json"),
            "self_correction_report": self._read_json(output_path / "self_correction_report.json"),
            "self_correction_params": self._read_json(output_path / "self_correction_params.json"),
            "evidence_review_report": self._read_json(output_path / "evidence_review_report.json"),
        }
        disclaimer = self.task.get("report_disclaimer", "Research support only.")
        title = self._report_title()
        if os.getenv("EBLOASCI_QWEN_MEDICAL_REPORT", "true").lower() in {"1", "true", "yes", "on"}:
            prompt = f"""
/no_think
You are an Ebola virus disease forecasting report agent for EbloaSci.
Write a concise Markdown report in a structure close to an executive forecasting reporter agent.
Use these sections in order:
1. Executive Summary
2. Outbreak Surveillance Context
3. Exposure And Text-Derived Signals
4. Forecast Model Performance
5. Forecast Interpretation
6. Self-Correction From Newly Uploaded Data
7. Figure-Specific Interpretation
8. Daily And Cumulative Forecast
9. Limitations And Risks
10. Recommendations
11. Disclaimer
Do not directly invent future case counts.
Discuss surveillance data, contact tracing, safe burial or funeral exposure, healthcare strain, cross-border mobility, reporting delay, environmental context, intervention context, forecast risk, uncertainty, and limitations.
Use the actual forecast_table_summary, calibration_report, and listed visualization paths. Interpret figures by name instead of giving generic comments.
If self_correction_report is present, explain how the previous forecast differed from newly observed data and how the correction parameters changed the current forecast.
Include this disclaimer exactly: {disclaimer}
Begin directly with this Markdown title and do not include reasoning text:
# {title}

Payload:
{json.dumps(payload, ensure_ascii=False, indent=2)}
"""
            try:
                from langchain_core.messages import HumanMessage

                content = self._clean_llm_report(_get_llm().invoke([HumanMessage(content=prompt)]).content)
                if content:
                    (output_path / "medical_forecast_report.md").write_text(content, encoding="utf-8")
                    return content
            except Exception as exc:
                payload["report_generation_warning"] = str(exc)

        content = self._fallback_report(payload, disclaimer)
        (output_path / "medical_forecast_report.md").write_text(content, encoding="utf-8")
        return content

    def _read_json(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _read_dataset_prompt(self) -> str:
        prompt_path = self.task.get("dataset_prompt_path")
        if not prompt_path:
            return ""
        path = Path(str(prompt_path))
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")[:6000]

    def _clean_llm_report(self, content: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        cleaned = re.sub(r"(?im)^\s*\.(MODEL|NO)\s*$", "", cleaned).strip()
        cleaned = re.sub(r"(?i)^\s*\.?(MODEL|NO)\s+", "", cleaned).strip()
        escaped_title = re.escape(self._report_title())
        title_match = re.search(rf"(?m)^#\s+{escaped_title}\b", cleaned)
        if title_match:
            return cleaned[title_match.start() :].strip()
        title_match = re.search(r"(?m)^#\s+Medical Infectious Disease Forecast Report\b", cleaned)
        if title_match:
            return cleaned[title_match.start() :].strip()
        return ""

    def _report_title(self) -> str:
        joined = " ".join(str(self.task.get(key, "")) for key in ["agent_name", "task_name", "disease", "pathogen"]).lower()
        if "ebloa" in joined or "ebola" in joined or "ebolavirus" in joined:
            return "EbloaSci Forecast Report"
        return "Medical Infectious Disease Forecast Report"

    def _fallback_report(self, payload: dict[str, Any], disclaimer: str) -> str:
        return f"""# {self._report_title()}

## Executive Summary
This report summarizes an EbloaSci forecasting run for `{payload['task'].get('task_name')}` in `{payload['task'].get('region')}`. Numerical forecasts come from EbloaSci forecasting backends rather than direct LLM generation.

## Outbreak Surveillance Context
Domain: {payload['task'].get('task_domain')}
Task: {payload['task'].get('task_name')}
Region: {payload['task'].get('region')}
Dataset: {payload['task'].get('data_path', 'not specified')}

### Dataset Prompt
{payload.get('dataset_prompt') or 'No dataset-specific prompt configured.'}

### Evidence Context
{payload.get('context_cards', [{}])[0].get('context_summary', 'No context summary available.')}

## Exposure And Text-Derived Signals
{json.dumps(payload.get('text_signal_report', {}), ensure_ascii=False, indent=2)}

### Model Strategy
{json.dumps(payload.get('model_strategy_report', {}), ensure_ascii=False, indent=2)}

### Backend Routing
{json.dumps(payload.get('forecast_backend_report', {}), ensure_ascii=False, indent=2)}

### Backend Comparison
{json.dumps(payload.get('backend_comparison_report', {}), ensure_ascii=False, indent=2)}

### EbloaSci Diagnostics
{json.dumps(payload.get('ebloasci_analysis_report', {}), ensure_ascii=False, indent=2)}

## Forecast Model Performance
### EbloaSci forecast report
{json.dumps(payload.get('ebloasci_forecast_report', {}), ensure_ascii=False, indent=2)}

Selected models:
{", ".join(payload.get('ebloasci_forecast_report', {}).get('selected_models', [])) or 'No selected models recorded.'}

### EbloaSci validation report
{json.dumps(payload.get('ebloasci_validation_report', {}), ensure_ascii=False, indent=2)}

### Horizon-specific metrics
{json.dumps(payload.get('ebloasci_forecast_report', {}).get('horizon_test_metrics', {}), ensure_ascii=False, indent=2)}

### Forecast model report
{json.dumps(payload.get('forecast_model_report', {}), ensure_ascii=False, indent=2)}

### Calibration
{json.dumps(payload.get('calibration_report', {}), ensure_ascii=False, indent=2)}

### Daily and cumulative forecast summary
{json.dumps(payload.get('forecast_table_summary', {}), ensure_ascii=False, indent=2)}

## Forecast Interpretation
The forecast should be interpreted together with the context card, risk threshold, and evidence quality. High-risk flags depend on the configured threshold rather than on clinical severity alone.

## Self-Correction From Newly Uploaded Data
### Previous forecast revision
{json.dumps(payload.get('self_correction_report', {}), ensure_ascii=False, indent=2)}

### Applied correction parameters
{json.dumps(payload.get('self_correction_params', {}), ensure_ascii=False, indent=2)}

When overlapping dates exist, EbloaSci compares the previous point forecast against newly uploaded observations and uses the realized error to adjust model weights, bias, scale, and uncertainty interval width in the current deterministic forecast.

## Figure-Specific Interpretation
- `forecast_comparison.png` shows agreement or disagreement among retained candidate models and the ensemble.
- `ensemble_forecast.png` shows the operational point forecast and approximate uncertainty interval.
- `daily_and_cumulative_forecast.png` shows each forecast day as incident cases and converts the same horizon into projected cumulative cases.
- `forecast_risk_trajectory.png` maps forecasted incidence against the configured risk threshold.
- `surveillance_overview.png` aligns observed cases with contextual surveillance covariates.

## Daily And Cumulative Forecast
The detailed daily table is saved at `point_forecast.csv`. It includes `point_forecast`, `q10`, `q90`, `cumulative_forecast`, `cumulative_q10`, and `cumulative_q90` for every forecast step.

## Limitations And Risks
{json.dumps(payload.get('evidence_review_report', {}), ensure_ascii=False, indent=2)}

## Recommendations
- Review `forecast_model_report.json` for backtest MAE and ensemble weights.
- Review `forecast_comparison.png`, `ensemble_forecast.png`, and `validation_model_performance.png` first; these are the core EbloaSci diagnostics retained for the public-health workflow.
- Review `horizon_error_profile.png` to see how forecast error changes from short to longer horizons.
- Review `surveillance_overview.png` and `forecast_risk_trajectory.png` for public-health interpretation of context and threshold-sensitive risk.
- If available, review `cases_vs_intervention_index.png` or `cases_vs_mobility_index.png` for direct case-context alignment.
- Replace the baseline ensemble with another validated domain model through `--forecast_path` for substantive analysis.

## Disclaimer
{disclaimer}
"""
