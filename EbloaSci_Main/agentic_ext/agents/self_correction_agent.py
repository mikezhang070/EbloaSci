from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_ext.tools.config_utils import task_from_config


class SelfCorrectionAgent:
    """Compare the last forecast against newly uploaded observations and emit correction parameters."""

    def __init__(self, task_config: str):
        self.task_config = task_config
        self.task = task_from_config(task_config)

    def run(self, output_dir: str, previous_dir: str | None = None) -> dict[str, Any]:
        output_path = Path(output_dir)
        previous_path = Path(previous_dir) if previous_dir else output_path
        output_path.mkdir(parents=True, exist_ok=True)

        data_path = Path(str(self.task.get("data_path", "")))
        target_column = str(self.task.get("target_column", "new_cases"))
        date_column = str(self.task.get("date_column", "date"))
        previous_forecast_path = previous_path / "point_forecast.csv"
        previous_model_forecasts_path = previous_path / "ebloasci_model_forecasts.csv"

        if not data_path.exists():
            report = self._empty_report(data_path, previous_forecast_path)
            self._write_outputs(output_path, report, [], {}, [])
            return report

        observed = self._load_observed(data_path, date_column, target_column)
        if previous_forecast_path.exists():
            forecast = self._load_forecast(previous_forecast_path)
            table = self._compare(forecast, observed, date_column, target_column)
            model_weights = self._model_weight_hints(previous_model_forecasts_path, observed, date_column, target_column)
            report_source = "saved_previous_forecast"
            forecast_path_for_report = str(previous_forecast_path)
            warnings = [] if table else ["No overlapping forecast dates found against current observed data."]
            if not table:
                retrospective = self._retrospective_correction(output_path, data_path, observed, date_column, target_column)
                if retrospective is not None:
                    table = retrospective["table"]
                    model_weights = retrospective["model_weights"]
                    report_source = "retrospective_old_data_split"
                    forecast_path_for_report = retrospective["forecast_path"]
                    warnings = [
                        "Saved previous point_forecast.csv had no overlapping observed dates; used retrospective old/new split calibration instead.",
                        *retrospective["warnings"],
                    ]
        else:
            retrospective = self._retrospective_correction(output_path, data_path, observed, date_column, target_column)
            if retrospective is None:
                report = self._empty_report(data_path, previous_forecast_path)
                self._write_outputs(output_path, report, [], {}, [])
                return report
            table = retrospective["table"]
            model_weights = retrospective["model_weights"]
            report_source = "retrospective_old_data_split"
            forecast_path_for_report = retrospective["forecast_path"]
            warnings = retrospective["warnings"]

        quality_flags = self._annotate_table_quality(table)
        params = self._params_from_table(table, model_weights)

        report = {
            "agent_name": "SelfCorrectionAgent",
            "evaluation_source": report_source,
            "previous_forecast_path": forecast_path_for_report,
            "observed_data_path": str(data_path),
            "matched_points": len(table),
            "latest_observed_date": self._latest_date(observed, date_column),
            "mean_actual": self._safe_mean([row["actual"] for row in table]),
            "mean_forecast": self._safe_mean([row["point_forecast"] for row in table]),
            "mae": self._safe_mean([abs(row["error_actual_minus_forecast"]) for row in table]),
            "bias_actual_minus_forecast": self._safe_mean([row["error_actual_minus_forecast"] for row in table]),
            "correction_params_path": str(output_path / "self_correction_params.json"),
            "revision_table_path": str(output_path / "forecast_revision_table.csv"),
            "data_quality_flags_path": str(output_path / "data_quality_flags.csv"),
            "suspected_outlier_points": sum(1 for row in table if row.get("quality_flag")),
            "used_points_for_correction": sum(1 for row in table if row.get("use_for_correction", True)),
            "warnings": warnings,
        }
        self._write_outputs(output_path, report, table, params, quality_flags)
        return report

    def _empty_report(self, data_path: Path, previous_forecast_path: Path) -> dict[str, Any]:
        warnings = []
        if not data_path.exists():
            warnings.append(f"Observed data not found: {data_path}")
        if not previous_forecast_path.exists():
            warnings.append(f"Previous forecast not found: {previous_forecast_path}")
        return {
            "agent_name": "SelfCorrectionAgent",
            "previous_forecast_path": str(previous_forecast_path),
            "observed_data_path": str(data_path),
            "matched_points": 0,
            "correction_params_path": "",
            "revision_table_path": "",
            "warnings": warnings,
        }

    def _retrospective_correction(
        self,
        output_path: Path,
        data_path: Path,
        observed: pd.DataFrame,
        date_column: str,
        target_column: str,
    ) -> dict[str, Any] | None:
        update_start = self._detect_update_start_date(data_path, date_column)
        if not update_start:
            return None

        full = pd.read_csv(data_path, encoding="utf-8-sig")
        if date_column not in full.columns or target_column not in full.columns:
            return None
        full[date_column] = pd.to_datetime(full[date_column], errors="coerce")
        full[target_column] = pd.to_numeric(full[target_column], errors="coerce")
        full = full.dropna(subset=[date_column, target_column]).sort_values(date_column).reset_index(drop=True)
        update_start_ts = pd.to_datetime(update_start, errors="coerce")
        if pd.isna(update_start_ts):
            return None

        train = full.loc[full[date_column] < update_start_ts].copy()
        actual_new = full.loc[full[date_column] >= update_start_ts].copy()
        if train.empty or actual_new.empty:
            return None

        last_train_date = train[date_column].max()
        latest_actual_date = actual_new[date_column].max()
        horizon = int((latest_actual_date.date() - last_train_date.date()).days)
        if horizon <= 0:
            return None

        test_dates = pd.date_range(last_train_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        train_payload = self._series_payload(train, date_column, target_column)
        test_payload = {
            "dates": [value.date().isoformat() for value in test_dates],
            "values": np.zeros(horizon, dtype=float),
            "rows": [{date_column: value.date().isoformat(), target_column: 0.0} for value in test_dates],
        }

        retro_dir = output_path / "self_correction_retrospective_baseline"
        retro_dir.mkdir(parents=True, exist_ok=True)
        from agentic_ext.agents.ebloasci_forecast_agent import EbloaSciPublicHealthForecastAgent

        EbloaSciPublicHealthForecastAgent(self.task_config).run(
            str(retro_dir),
            series_override=train_payload,
            test_series_override=test_payload,
            slice_metadata={
                "scope": "self_correction_retrospective",
                "update_start_date": update_start,
                "old_data_end_date": last_train_date.date().isoformat(),
                "new_data_end_date": latest_actual_date.date().isoformat(),
            },
            generate_visualizations=False,
        )

        forecast_path = retro_dir / "ebloasci_point_forecast.csv"
        if not forecast_path.exists():
            return None
        forecast = self._load_forecast(forecast_path)
        table = self._compare(forecast, observed, date_column, target_column)
        model_weights = self._model_weight_hints(retro_dir / "ebloasci_model_forecasts.csv", observed, date_column, target_column)
        return {
            "forecast_path": str(forecast_path),
            "table": table,
            "model_weights": model_weights,
            "warnings": [
                "No saved previous point_forecast.csv was found; generated a retrospective baseline by splitting current data into old rows and newly uploaded rows.",
                f"Retrospective old-data end date: {last_train_date.date().isoformat()}",
                f"Retrospective new-data start date: {update_start}",
            ],
        }

    def _detect_update_start_date(self, data_path: Path, date_column: str) -> str | None:
        env_value = os.getenv("EBLOASCI_SELF_CORRECTION_UPDATE_START", "").strip()
        if env_value:
            return env_value
        for key in ["update_start_date", "recent_update_start_date", "calibration_start_date"]:
            value = str(self.task.get(key, "")).strip()
            if value:
                return value

        append_path = data_path.parent / "append_recent_updates.csv"
        if append_path.exists():
            detected = self._min_date_from_csv(append_path, date_column)
            if detected:
                return detected

        raw_path = data_path.parent / "case_curator_raw_records.jsonl"
        if raw_path.exists():
            dates: list[str] = []
            with raw_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except Exception:
                        continue
                    source_file = str(record.get("source_file", "")).lower()
                    source_name = Path(source_file).name
                    is_update_source = self._is_update_source_name(source_name)
                    if not is_update_source:
                        continue
                    parsed = pd.to_datetime(record.get("date"), errors="coerce")
                    if pd.notna(parsed):
                        dates.append(parsed.date().isoformat())
            if dates:
                return min(dates)
        detected = self._detect_update_start_from_manifest(data_path.parent, date_column)
        if detected:
            return detected
        return None

    def _is_update_source_name(self, source_name: str) -> bool:
        name = source_name.lower()
        if "append" in name:
            return True
        if "recent_update" in name or "update_append" in name:
            return True
        if name.startswith("append_") or name.startswith("updates_"):
            return True
        return False

    def _detect_update_start_from_manifest(self, dataset_dir: Path, date_column: str) -> str | None:
        manifest_path = dataset_dir / "sources_manifest.csv"
        if not manifest_path.exists():
            return None
        try:
            manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
        except Exception:
            return None
        if "file_path" not in manifest.columns:
            return None
        dates: list[str] = []
        for raw_path in manifest["file_path"].dropna().astype(str):
            source_name = Path(raw_path).name.lower()
            if not self._is_update_source_name(source_name):
                continue
            candidate = Path(raw_path)
            if not candidate.exists():
                continue
            detected = self._min_date_from_csv(candidate, date_column)
            if detected:
                dates.append(detected)
        return min(dates) if dates else None

    def _min_date_from_csv(self, path: Path, date_column: str) -> str | None:
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            return None
        if date_column not in df.columns:
            return None
        parsed = pd.to_datetime(df[date_column], errors="coerce").dropna()
        if parsed.empty:
            return None
        return parsed.min().date().isoformat()

    def _series_payload(self, df: pd.DataFrame, date_column: str, target_column: str) -> dict[str, Any]:
        working = df.copy()
        working[date_column] = pd.to_datetime(working[date_column], errors="coerce")
        working[target_column] = pd.to_numeric(working[target_column], errors="coerce")
        working = working.dropna(subset=[date_column, target_column]).sort_values(date_column).reset_index(drop=True)
        rows: list[dict[str, Any]] = []
        for _, row in working.iterrows():
            payload_row = {}
            for key, value in row.to_dict().items():
                if hasattr(value, "isoformat"):
                    payload_row[key] = value.isoformat()
                else:
                    payload_row[key] = value
            rows.append(payload_row)
        return {
            "dates": [value.date().isoformat() for value in working[date_column]],
            "values": working[target_column].to_numpy(dtype=float),
            "rows": rows,
        }

    def _load_observed(self, data_path: Path, date_column: str, target_column: str) -> pd.DataFrame:
        df = pd.read_csv(data_path, encoding="utf-8-sig")
        if date_column not in df.columns:
            raise ValueError(f"Date column '{date_column}' not found in {data_path}")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in {data_path}")
        out = df[[date_column, target_column]].copy()
        out[date_column] = pd.to_datetime(out[date_column], errors="coerce").dt.date.astype("string")
        out[target_column] = pd.to_numeric(out[target_column], errors="coerce")
        return out.dropna(subset=[date_column, target_column]).groupby(date_column, as_index=False)[target_column].max()

    def _load_forecast(self, forecast_path: Path) -> pd.DataFrame:
        df = pd.read_csv(forecast_path, encoding="utf-8-sig")
        if "date" not in df.columns or "point_forecast" not in df.columns:
            raise ValueError(f"Forecast must contain date and point_forecast columns: {forecast_path}")
        out = df[["step", "date", "point_forecast"]].copy() if "step" in df.columns else df[["date", "point_forecast"]].copy()
        if "step" not in out.columns:
            out.insert(0, "step", np.arange(1, len(out) + 1))
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date.astype("string")
        out["point_forecast"] = pd.to_numeric(out["point_forecast"], errors="coerce")
        return out.dropna(subset=["date", "point_forecast"])

    def _compare(self, forecast: pd.DataFrame, observed: pd.DataFrame, date_column: str, target_column: str) -> list[dict[str, Any]]:
        merged = forecast.merge(observed, left_on="date", right_on=date_column, how="inner")
        rows = []
        for _, row in merged.iterrows():
            actual = float(row[target_column])
            pred = float(row["point_forecast"])
            rows.append(
                {
                    "step": int(row["step"]),
                    "date": str(row["date"]),
                    "point_forecast": pred,
                    "actual": actual,
                    "error_actual_minus_forecast": actual - pred,
                    "absolute_error": abs(actual - pred),
                }
            )
        return rows

    def _model_weight_hints(
        self,
        model_forecast_path: Path,
        observed: pd.DataFrame,
        date_column: str,
        target_column: str,
    ) -> dict[str, float]:
        if not model_forecast_path.exists():
            return {}
        model_df = pd.read_csv(model_forecast_path, encoding="utf-8-sig")
        if "date" not in model_df.columns:
            return {}
        model_df["date"] = pd.to_datetime(model_df["date"], errors="coerce").dt.date.astype("string")
        merged = model_df.merge(observed, left_on="date", right_on=date_column, how="inner")
        if merged.empty:
            return {}
        candidate_cols = [col for col in model_df.columns if col not in {"step", "date", "ensemble"}]
        maes: dict[str, float] = {}
        actual = pd.to_numeric(merged[target_column], errors="coerce").to_numpy(dtype=float)
        for col in candidate_cols:
            pred = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(pred) & np.isfinite(actual)
            if valid.any():
                maes[col] = float(np.mean(np.abs(actual[valid] - pred[valid])))
        if not maes:
            return {}
        inv = {name: 1.0 / max(value, 1e-6) for name, value in maes.items()}
        total = sum(inv.values())
        return {name: value / total for name, value in inv.items()} if total > 0 else {}

    def _params_from_table(self, table: list[dict[str, Any]], model_weights: dict[str, float]) -> dict[str, Any]:
        if not table:
            return {
                "enabled": False,
                "reason": "No overlapping forecast/actual dates.",
                "additive_bias": 0.0,
                "multiplicative_scale": 1.0,
                "interval_inflation": 1.0,
                "model_weight_hints": {},
            }
        correction_rows = [row for row in table if row.get("use_for_correction", True)]
        if len(correction_rows) < 3:
            correction_rows = table
        actual = np.array([row["actual"] for row in correction_rows], dtype=float)
        pred = np.array([row["point_forecast"] for row in correction_rows], dtype=float)
        errors = actual - pred
        shrink = min(0.65, len(correction_rows) / (len(correction_rows) + 6.0))
        additive_bias = float(np.median(errors) * shrink)
        ratio = actual / np.maximum(pred, 1e-6)
        ratio = ratio[np.isfinite(ratio)]
        raw_scale = float(np.median(ratio)) if len(ratio) else 1.0
        multiplicative_scale = float(1.0 + (raw_scale - 1.0) * shrink)
        multiplicative_scale = float(np.clip(multiplicative_scale, 0.5, 1.8))
        mae = float(np.mean(np.abs(errors)))
        interval_inflation = float(np.clip(1.0 + mae / max(float(np.mean(actual)), 1.0) * 0.35, 1.0, 2.5))
        excluded = [row["date"] for row in table if not row.get("use_for_correction", True)]
        return {
            "enabled": True,
            "matched_points": len(table),
            "used_points_for_correction": len(correction_rows),
            "excluded_points_from_correction": len(excluded),
            "excluded_dates": excluded,
            "additive_bias": additive_bias,
            "multiplicative_scale": multiplicative_scale,
            "interval_inflation": interval_inflation,
            "model_weight_hints": model_weights,
            "correction_estimator": "robust_median_error_and_median_ratio",
            "notes": "Correction parameters are based on realized forecast error from newly uploaded observations. Suspected extreme points are retained for audit but down-weighted/excluded from bias-scale estimation. They adjust deterministic model output, not LLM-generated case counts.",
        }

    def _annotate_table_quality(self, table: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not table:
            return []
        actual = np.array([row["actual"] for row in table], dtype=float)
        pred = np.array([row["point_forecast"] for row in table], dtype=float)
        median_actual = float(np.median(actual))
        mad = float(np.median(np.abs(actual - median_actual)))
        robust_scale = max(1.4826 * mad, 1.0)
        q25, q75 = np.percentile(actual, [25, 75])
        iqr = max(float(q75 - q25), 1.0)
        upper_iqr = float(q75 + 3.0 * iqr)
        flags: list[dict[str, Any]] = []
        for idx, row in enumerate(table):
            value = float(row["actual"])
            forecast = float(row["point_forecast"])
            robust_z = abs(value - median_actual) / robust_scale
            ratio = value / max(forecast, 1.0)
            reasons: list[str] = []
            if value >= upper_iqr and robust_z >= 4.0 and ratio >= 4.0:
                reasons.append("possible_outlier_or_cumulative_misparse")
            if value >= 1000 and ratio >= 5.0:
                reasons.append("large_value_requires_source_review")
            if forecast <= 0 and value > 0:
                reasons.append("positive_actual_after_zero_forecast")
            quality_flag = ";".join(dict.fromkeys(reasons))
            use_for_correction = quality_flag == ""
            row["quality_flag"] = quality_flag
            row["use_for_correction"] = use_for_correction
            row["robust_z"] = round(float(robust_z), 6)
            row["actual_to_forecast_ratio"] = round(float(ratio), 6)
            if quality_flag:
                flags.append(
                    {
                        "date": row["date"],
                        "actual": value,
                        "point_forecast": forecast,
                        "quality_flag": quality_flag,
                        "robust_z": row["robust_z"],
                        "actual_to_forecast_ratio": row["actual_to_forecast_ratio"],
                        "action": "retained_in_revision_table_excluded_from_bias_scale_estimation",
                    }
                )
        return flags

    def _write_outputs(
        self,
        output_path: Path,
        report: dict[str, Any],
        table: list[dict[str, Any]],
        params: dict[str, Any],
        quality_flags: list[dict[str, Any]],
    ) -> None:
        if not params:
            params = {"enabled": False, "reason": "No previous forecast evaluation available."}
        (output_path / "self_correction_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_path / "self_correction_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
        with (output_path / "forecast_revision_table.csv").open("w", encoding="utf-8", newline="") as handle:
            fieldnames = [
                "step",
                "date",
                "point_forecast",
                "actual",
                "error_actual_minus_forecast",
                "absolute_error",
                "quality_flag",
                "use_for_correction",
                "robust_z",
                "actual_to_forecast_ratio",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(table)
        with (output_path / "data_quality_flags.csv").open("w", encoding="utf-8", newline="") as handle:
            fieldnames = ["date", "actual", "point_forecast", "quality_flag", "robust_z", "actual_to_forecast_ratio", "action"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(quality_flags)
        summary = self._summary_markdown(report, params)
        (output_path / "forecast_revision_summary.md").write_text(summary, encoding="utf-8")

    def _summary_markdown(self, report: dict[str, Any], params: dict[str, Any]) -> str:
        return f"""# EbloaSci Self-Correction Summary

Matched forecast dates: {report.get('matched_points', 0)}

Previous forecast MAE against newly uploaded observations: {report.get('mae', 'NA')}

Bias, actual minus forecast: {report.get('bias_actual_minus_forecast', 'NA')}

Applied additive bias: {params.get('additive_bias', 0.0)}

Applied multiplicative scale: {params.get('multiplicative_scale', 1.0)}

Interval inflation: {params.get('interval_inflation', 1.0)}

Model weight hints: {json.dumps(params.get('model_weight_hints', {}), ensure_ascii=False)}

This self-correction is based only on observed data that arrived after the previous forecast. It does not allow an LLM to invent future case counts.
"""

    def _latest_date(self, observed: pd.DataFrame, date_column: str) -> str:
        if observed.empty or date_column not in observed.columns:
            return ""
        return str(observed[date_column].max())

    def _safe_mean(self, values: list[float]) -> float | None:
        if not values:
            return None
        return float(np.mean(np.array(values, dtype=float)))
