from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import write_json


class EpiFeatureAgent:
    """Engineer epidemiology-aware forecasting features from task data."""

    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(
        self,
        output_dir: str,
        data_override: pd.DataFrame | None = None,
        text_signal_path: str | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        df = data_override.copy() if data_override is not None else self._load_dataframe()
        if df.empty:
            report = {
                "status": "empty",
                "feature_path": "",
                "model_target_column": self._model_target_column(),
                "task_target_column": self.task.get("target_column"),
                "target_mode": self._target_mode(),
            }
            write_json(output_path / "epi_feature_report.json", report)
            return report

        enriched = self._engineer_features(df, text_signal_path=text_signal_path)
        feature_path = output_path / "epi_features.csv"
        enriched.to_csv(feature_path, index=False, encoding="utf-8")

        report = {
            "status": "ok",
            "feature_path": str(feature_path),
            "rows": int(len(enriched)),
            "columns": list(enriched.columns),
            "task_target_column": self.task.get("target_column"),
            "model_target_column": self._model_target_column(),
            "target_mode": self._target_mode(),
            "engineered_columns": [col for col in enriched.columns if col.startswith(("lag_", "roll_", "growth_", "delta_", "is_", "model_"))],
            "text_signal_path": text_signal_path or "",
            "notes": "Features include lag, rolling, growth, intervention-change covariates, and text-derived signals for outbreak-aware forecasting.",
        }
        write_json(output_path / "epi_feature_report.json", report)
        return report

    def _load_dataframe(self) -> pd.DataFrame:
        data_path = Path(str(self.task.get("data_path", "")))
        if not data_path.exists():
            return pd.DataFrame()
        return pd.read_csv(data_path, encoding="utf-8-sig")

    def _target_mode(self) -> str:
        target = str(self.task.get("target_column", "")).lower()
        if "cumul" in target or "total" in target:
            return "cumulative"
        return "incidence"

    def _model_target_column(self) -> str:
        return "model_target_cases"

    def _engineer_features(self, df: pd.DataFrame, text_signal_path: str | None = None) -> pd.DataFrame:
        target_column = str(self.task.get("target_column", "value"))
        date_column = str(self.task.get("date_column", "date"))
        out = df.copy()

        # The task loader may preserve the date column both as a DatetimeIndex and
        # as an explicit column. Normalize here so downstream sort/merge operations
        # always see `date_column` as a plain column only.
        if date_column in out.columns and date_column in list(out.index.names):
            out = out.reset_index(drop=True)

        if date_column in out.columns:
            parsed = pd.to_datetime(out[date_column], errors="coerce")
            if parsed.notna().sum() > 0:
                out[date_column] = pd.Series(parsed.to_numpy())
                out = out.sort_values(date_column).reset_index(drop=True)

        out = self._merge_text_signals(out, text_signal_path)

        out[target_column] = pd.to_numeric(out[target_column], errors="coerce")
        out = out.dropna(subset=[target_column]).reset_index(drop=True)

        if self._target_mode() == "cumulative":
            increments = out[target_column].diff().fillna(out[target_column]).clip(lower=0.0)
            out[self._model_target_column()] = increments
            out["original_cumulative_target"] = out[target_column]
        else:
            out[self._model_target_column()] = out[target_column].clip(lower=0.0)

        model_target = out[self._model_target_column()].astype(float)
        out["lag_1_cases"] = model_target.shift(1)
        out["lag_3_cases"] = model_target.shift(3)
        out["lag_7_cases"] = model_target.shift(7)
        out["roll_mean_3_cases"] = model_target.shift(1).rolling(3, min_periods=1).mean()
        out["roll_mean_7_cases"] = model_target.shift(1).rolling(7, min_periods=1).mean()
        out["roll_std_7_cases"] = model_target.shift(1).rolling(7, min_periods=2).std()
        out["growth_rate_1"] = (model_target - model_target.shift(1)) / np.maximum(model_target.shift(1).abs(), 1.0)
        out["growth_rate_7"] = (model_target - model_target.shift(7)) / np.maximum(model_target.shift(7).abs(), 1.0)

        for column in [
            "intervention_index",
            "mobility_index",
            "behavior_response_index",
            "flight_volume",
            "active_cases",
            "deaths",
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
        ]:
            if column in out.columns:
                out[column] = pd.to_numeric(out[column], errors="coerce")
                out[f"delta_{column}"] = out[column].diff()
                out[f"lag1_{column}"] = out[column].shift(1)
                out[f"roll3_{column}"] = out[column].shift(1).rolling(3, min_periods=1).mean()

        for column in ["is_imputed", "intervention_imputed", "mobility_imputed", "behavior_imputed"]:
            if column in out.columns:
                out[f"is_{column}"] = out[column].astype(str).str.lower().isin({"1", "true", "yes"}).astype(int)

        if "day_index" not in out.columns:
            out["day_index"] = np.arange(len(out))

        numeric_cols = out.select_dtypes(include=[np.number]).columns
        out[numeric_cols] = out[numeric_cols].replace([np.inf, -np.inf], np.nan)
        out[numeric_cols] = out[numeric_cols].ffill().fillna(0.0)
        return out

    def _merge_text_signals(self, df: pd.DataFrame, text_signal_path: str | None) -> pd.DataFrame:
        if not text_signal_path:
            return df
        signal_file = Path(text_signal_path)
        if not signal_file.exists():
            return df

        date_column = str(self.task.get("date_column", "date"))
        signals = pd.read_csv(signal_file, encoding="utf-8-sig")
        if signals.empty:
            return df

        out = df.copy()
        if date_column in out.columns and date_column in list(out.index.names):
            out = out.reset_index(drop=True)
        if date_column in out.columns and date_column in signals.columns:
            out[date_column] = pd.Series(pd.to_datetime(out[date_column], errors="coerce").to_numpy())
            signals[date_column] = pd.Series(pd.to_datetime(signals[date_column], errors="coerce").to_numpy())
            out = out.merge(signals, on=date_column, how="left")
        elif "row_index" in signals.columns:
            out = out.reset_index(drop=True)
            out["row_index"] = np.arange(len(out))
            out = out.merge(signals, on="row_index", how="left").drop(columns=["row_index"])

        signal_cols = [col for col in signals.columns if col.startswith("text_")]
        if signal_cols:
            out[signal_cols] = out[signal_cols].apply(pd.to_numeric, errors="coerce").ffill().fillna(0.0)
        return out
