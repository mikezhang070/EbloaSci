from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import write_json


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
        max_tokens=int(os.getenv("EBLOASCI_MODEL_STRATEGY_MAX_TOKENS", "900")),
    )


class ModelStrategyAgent:
    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(
        self,
        output_dir: str,
        series_payload: dict[str, Any],
        feature_report: dict[str, Any],
        context_cards: list[dict[str, Any]] | None = None,
        diagnostics_report: dict[str, Any] | None = None,
        slice_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        summary = self._series_summary(series_payload, feature_report, slice_metadata)
        strategy = self._fallback_strategy(summary, feature_report)
        if os.getenv("EBLOASCI_QWEN_MODEL_STRATEGY", "true").lower() in {"1", "true", "yes", "on"}:
            try:
                strategy = self._llm_strategy(
                    summary=summary,
                    feature_report=feature_report,
                    context_cards=context_cards or [],
                    diagnostics_report=diagnostics_report or {},
                    fallback=strategy,
                )
            except Exception as exc:
                strategy.setdefault("notes", []).append(f"Qwen model-strategy generation failed: {exc}")

        strategy["task_name"] = self.task.get("task_name")
        strategy["task_domain"] = self.task.get("task_domain", "public_health")
        strategy["slice_metadata"] = slice_metadata or {}
        strategy["series_summary"] = summary

        report_name = "model_strategy_report.json"
        if slice_metadata and "slice_id" in slice_metadata:
            report_name = f"model_strategy_slice_{int(slice_metadata['slice_id']):03d}.json"
            write_json(output_path / report_name, strategy)
        write_json(output_path / "model_strategy_report.json", strategy)
        return strategy

    def _series_summary(
        self,
        series_payload: dict[str, Any],
        feature_report: dict[str, Any],
        slice_metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        values = np.array(series_payload.get("values", []), dtype=float)
        zeros = int(np.sum(values <= 0)) if values.size else 0
        zero_ratio = float(zeros / values.size) if values.size else 0.0
        summary = {
            "n_obs": int(values.size),
            "zero_ratio": zero_ratio,
            "mean": float(np.mean(values)) if values.size else 0.0,
            "std": float(np.std(values)) if values.size else 0.0,
            "max": float(np.max(values)) if values.size else 0.0,
            "min": float(np.min(values)) if values.size else 0.0,
            "target_mode": feature_report.get("target_mode", "incidence"),
            "engineered_feature_count": len(feature_report.get("engineered_columns", [])),
            "slice_mode": (slice_metadata or {}).get("slice_mode", "root"),
            "non_negative_target": bool(self.task.get("non_negative_target", True)),
            "configured_backend": "ebloasci",
        }
        if values.size >= 2:
            summary["recent_trend"] = float(values[-1] - values[max(0, values.size - min(7, values.size))])
        else:
            summary["recent_trend"] = 0.0
        return summary

    def _fallback_strategy(self, summary: dict[str, Any], feature_report: dict[str, Any]) -> dict[str, Any]:
        n_obs = int(summary.get("n_obs", 0))
        zero_ratio = float(summary.get("zero_ratio", 0.0))
        target_mode = str(summary.get("target_mode", "incidence"))
        if n_obs < 24:
            series_mode = "short_series_mode"
            candidate_models = ["ARIMA", "RandomWalk", "ExponentialSmoothing", "MovingAverage", "DampedTrend", "ExogenousLinear", "ExogenousRidge"]
            excluded = ["LSTM", "Transformer", "XGBoost", "LightGBM", "RandomForest", "SVR"]
        elif n_obs < 96:
            series_mode = "medium_series_mode"
            candidate_models = [
                "ARIMA",
                "ExponentialSmoothing",
                "MovingAverage",
                "DampedTrend",
                "ExogenousLinear",
                "ExogenousRidge",
                "PoissonRegression",
                "GradientBoosting",
                "RandomForest",
                "SVR",
            ]
            excluded = ["LSTM", "Transformer", "XGBoost", "LightGBM"]
        else:
            series_mode = "long_series_mode"
            candidate_models = [
                "ARIMA",
                "ExponentialSmoothing",
                "ExogenousLinear",
                "ExogenousRidge",
                "PoissonRegression",
                "GradientBoosting",
                "RandomForest",
                "SVR",
                "LSTM",
                "Transformer",
                "XGBoost",
                "LightGBM",
            ]
            excluded = []

        preferred_backend = "ebloasci"
        if zero_ratio > 0.35 or target_mode == "incidence":
            if "PoissonRegression" not in candidate_models and n_obs >= 24:
                candidate_models.append("PoissonRegression")
        if zero_ratio > 0.5:
            excluded.extend(["LSTM", "Transformer"])
        excluded = list(dict.fromkeys(excluded))
        candidate_models = [model for model in dict.fromkeys(candidate_models) if model not in excluded]

        return {
            "recommended_mode": series_mode,
            "preferred_backend": preferred_backend,
            "candidate_model_families": candidate_models,
            "excluded_model_families": excluded,
            "reasoning": [
                f"Observed {n_obs} time points.",
                f"Zero-value ratio is {zero_ratio:.2f}.",
                f"Target mode is {target_mode}.",
                "Use validation and forecast metrics to finalize model choice; strategy only defines the candidate pool.",
            ],
            "notes": [],
        }

    def _llm_strategy(
        self,
        summary: dict[str, Any],
        feature_report: dict[str, Any],
        context_cards: list[dict[str, Any]],
        diagnostics_report: dict[str, Any],
        fallback: dict[str, Any],
    ) -> dict[str, Any]:
        dataset_prompt = self._read_dataset_prompt()
        prompt = f"""
/no_think
You are a public-health forecasting model strategy agent.
Do not forecast numbers. Do not invent performance metrics.
Your job is to choose a model-space strategy for the EbloaSci forecasting core.
The final model selection will still be determined by validation metrics.

Task:
{json.dumps(self.task, ensure_ascii=False, indent=2)}

Series summary:
{json.dumps(summary, ensure_ascii=False, indent=2)}

Feature report:
{json.dumps(feature_report, ensure_ascii=False, indent=2)}

Context cards:
{json.dumps(context_cards[:2], ensure_ascii=False, indent=2)}

Diagnostics report:
{json.dumps(diagnostics_report, ensure_ascii=False, indent=2)}

Dataset prompt:
{dataset_prompt}

Fallback strategy:
{json.dumps(fallback, ensure_ascii=False, indent=2)}

Return valid JSON only with:
{{
  "recommended_mode": "short_series_mode|medium_series_mode|long_series_mode",
  "preferred_backend": "ebloasci",
  "candidate_model_families": ["model names"],
  "excluded_model_families": ["model names"],
  "reasoning": ["short rationale"]
}}
"""
        from langchain_core.messages import HumanMessage

        response = _get_llm().invoke([HumanMessage(content=prompt)])
        parsed = json.loads(self._extract_json_object(getattr(response, "content", "{}")))
        strategy = {
            "recommended_mode": parsed.get("recommended_mode", fallback["recommended_mode"]),
            "preferred_backend": "ebloasci",
            "candidate_model_families": parsed.get("candidate_model_families", fallback["candidate_model_families"]),
            "excluded_model_families": parsed.get("excluded_model_families", fallback["excluded_model_families"]),
            "reasoning": parsed.get("reasoning", fallback["reasoning"]),
            "notes": fallback.get("notes", []),
        }
        strategy["candidate_model_families"] = [str(item) for item in strategy["candidate_model_families"]]
        strategy["excluded_model_families"] = [str(item) for item in strategy["excluded_model_families"]]
        if not strategy["candidate_model_families"]:
            strategy["candidate_model_families"] = fallback["candidate_model_families"]
        return strategy

    def _read_dataset_prompt(self) -> str:
        prompt_path = self.task.get("dataset_prompt_path")
        if not prompt_path:
            return ""
        path = Path(str(prompt_path))
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")[:4000]

    def _extract_json_object(self, content: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            return match.group(0)
        return cleaned
