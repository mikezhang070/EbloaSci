from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import write_json


class CalibrationRiskAgent:
    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(
        self,
        forecast_path: str | None,
        output_dir: str,
        observed_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        threshold = self.task.get("risk_threshold")
        ebloasci_report = self._read_json(output_path / "ebloasci_forecast_report.json")
        observed = self._coerce_series(observed_override) if observed_override is not None else self._load_task_series()
        values = self._load_forecast_values(forecast_path)
        forecast_source = forecast_path or ""
        model_report: dict[str, Any] = {}
        model_forecasts: dict[str, np.ndarray] = {}
        if values.size == 0:
            values, model_report, model_forecasts = self._forecast_from_task_models(observed["values"])
            forecast_source = self.task.get("data_path", "naive_zero_fallback")
        if values.size == 0:
            values = np.zeros(int(self.task.get("horizon", 30)), dtype=float)
            forecast_source = "naive_zero_fallback"

        intervals = self._build_intervals(values, observed["values"])
        forecast_dates = self._future_dates(observed["dates"], len(values))
        cumulative_base = self._last_observed_cumulative(observed)
        cumulative_point = cumulative_base + np.cumsum(np.maximum(0.0, values))
        cumulative_q10 = cumulative_base + np.cumsum(np.maximum(0.0, intervals["q10"]))
        cumulative_q90 = cumulative_base + np.cumsum(np.maximum(0.0, intervals["q90"]))
        rows = []
        for idx, value in enumerate(values, 1):
            clipped_value = float(max(0, value))
            risk_level = "unknown"
            prob_above = None
            if threshold is not None:
                prob_above = float(clipped_value >= float(threshold))
                risk_level = "high" if clipped_value >= float(threshold) else "low"
            rows.append(
                {
                    "step": idx,
                    "date": forecast_dates[idx - 1] if idx - 1 < len(forecast_dates) else "",
                    "point_forecast": clipped_value,
                    "q10": float(max(0, intervals["q10"][idx - 1])),
                    "q50": clipped_value,
                    "q90": float(max(0, intervals["q90"][idx - 1])),
                    "cumulative_forecast": float(cumulative_point[idx - 1]),
                    "cumulative_q10": float(cumulative_q10[idx - 1]),
                    "cumulative_q90": float(cumulative_q90[idx - 1]),
                    "risk_threshold": threshold,
                    "prob_above_threshold": prob_above,
                    "risk_level": risk_level,
                }
            )

        with (output_path / "forecast_risk_table.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        with (output_path / "point_forecast.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "step",
                    "date",
                    "point_forecast",
                    "q10",
                    "q50",
                    "q90",
                    "cumulative_forecast",
                    "cumulative_q10",
                    "cumulative_q90",
                ],
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: row[key]
                        for key in [
                            "step",
                            "date",
                            "point_forecast",
                            "q10",
                            "q50",
                            "q90",
                            "cumulative_forecast",
                            "cumulative_q10",
                            "cumulative_q90",
                        ]
                    }
                )

        forecast_summary = self._forecast_summary(rows, cumulative_base)
        write_json(output_path / "forecast_table_summary.json", forecast_summary)

        if model_forecasts:
            self._write_model_forecasts(output_path / "model_forecasts.csv", forecast_dates, model_forecasts, values)
        if model_report:
            write_json(output_path / "forecast_model_report.json", model_report)
            write_json(
                output_path / "ebloasci_forecast_report.json",
                {
                    "individual_predictions": {name: forecast.tolist() for name, forecast in model_forecasts.items()},
                    "ensemble_predictions": {
                        "predictions": values.tolist(),
                        "method_used": model_report.get("method"),
                        "weights_used": model_report.get("ensemble_weights", {}),
                    },
                    "forecast_metrics": {
                        "models": list(model_forecasts.keys()),
                        "forecast_horizon": len(values),
                    },
                    "visualizations": {
                        "forecast_comparison": str(output_path / "forecast_comparison.png"),
                        "ensemble_forecast": str(output_path / "ensemble_forecast.png"),
                        "forecast_distribution": str(output_path / "forecast_distribution.png"),
                    },
                },
            )

        visualizations, plot_warnings = self._generate_visualizations(
            output_path,
            observed,
            values,
            intervals,
            rows,
            threshold,
            model_forecasts,
            prefer_ebloasci_core=bool(ebloasci_report.get("visualizations")),
        )
        report = {
            "forecast_count": len(rows),
            "risk_threshold": threshold,
            "max_point_forecast": float(np.max(values)) if values.size else None,
            "mean_point_forecast": float(np.mean(values)) if values.size else None,
            "high_risk_steps": sum(1 for row in rows if row["risk_level"] == "high"),
            "total_forecast_cases": forecast_summary["total_forecast_cases"],
            "starting_cumulative_cases": forecast_summary["starting_cumulative_cases"],
            "ending_cumulative_forecast": forecast_summary["ending_cumulative_forecast"],
            "peak_daily_forecast": forecast_summary["peak_daily_forecast"],
            "peak_forecast_date": forecast_summary["peak_forecast_date"],
            "forecast_source": forecast_source,
            "forecast_method": self._forecast_method_label(forecast_path, model_report),
            "point_forecast_path": str(output_path / "point_forecast.csv"),
            "forecast_risk_table_path": str(output_path / "forecast_risk_table.csv"),
            "forecast_table_summary_path": str(output_path / "forecast_table_summary.json"),
            "model_forecasts_path": str(output_path / "model_forecasts.csv") if model_forecasts else "",
            "forecast_model_report_path": str(output_path / "forecast_model_report.json") if model_report else "",
            "ebloasci_forecast_report_path": str(output_path / "ebloasci_forecast_report.json") if ebloasci_report else "",
            "ebloasci_point_forecast_path": ebloasci_report.get("point_forecast_path", ""),
            "ebloasci_model_forecasts_path": ebloasci_report.get("model_forecasts_path", ""),
            "ebloasci_visualizations": ebloasci_report.get("visualizations", []),
            "visualizations": self._merge_visualizations(visualizations, ebloasci_report.get("visualizations", [])),
            "warnings": plot_warnings,
        }
        write_json(output_path / "calibration_report.json", report)
        return report

    def _coerce_series(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        if not payload:
            return {"dates": [], "values": np.array([], dtype=float), "rows": []}
        return {
            "dates": [str(value) for value in payload.get("dates", [])],
            "values": np.array(payload.get("values", []), dtype=float),
            "rows": payload.get("rows") or [],
        }

    def _forecast_method_label(self, forecast_path: str | None, model_report: dict[str, Any]) -> str:
        if forecast_path and Path(forecast_path).name.startswith("ebloasci_"):
            return "ebloasci_public_health_core"
        if forecast_path:
            return "provided_forecast"
        return model_report.get("method", "task_data_baseline_ensemble")

    def _last_observed_cumulative(self, observed: dict[str, Any]) -> float:
        rows = observed.get("rows") or []
        for column in ["cumulative_cases", "total_cases", "cases_cumulative"]:
            values = []
            for row in rows:
                raw = row.get(column)
                if raw in {None, ""}:
                    continue
                try:
                    values.append(float(raw))
                except Exception:
                    values = []
                    break
            if values:
                return float(max(0.0, values[-1]))
        observed_values = np.array(observed.get("values", []), dtype=float)
        if observed_values.size:
            return float(np.sum(np.maximum(0.0, observed_values)))
        return 0.0

    def _forecast_summary(self, rows: list[dict[str, Any]], cumulative_base: float) -> dict[str, Any]:
        if not rows:
            return {
                "forecast_days": 0,
                "starting_cumulative_cases": float(cumulative_base),
                "total_forecast_cases": 0.0,
                "ending_cumulative_forecast": float(cumulative_base),
                "peak_daily_forecast": 0.0,
                "peak_forecast_date": "",
                "first_forecast_date": "",
                "last_forecast_date": "",
            }
        daily = np.array([float(row["point_forecast"]) for row in rows], dtype=float)
        peak_idx = int(np.argmax(daily)) if daily.size else 0
        return {
            "forecast_days": int(len(rows)),
            "starting_cumulative_cases": float(cumulative_base),
            "total_forecast_cases": float(np.sum(daily)),
            "ending_cumulative_forecast": float(rows[-1]["cumulative_forecast"]),
            "peak_daily_forecast": float(daily[peak_idx]),
            "peak_forecast_date": str(rows[peak_idx].get("date", "")),
            "first_forecast_date": str(rows[0].get("date", "")),
            "last_forecast_date": str(rows[-1].get("date", "")),
        }

    def _read_json(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _merge_visualizations(self, public_health_paths: list[str], ebloasci_paths: list[str]) -> list[str]:
        merged: list[str] = []
        for path in [*ebloasci_paths, *public_health_paths]:
            if path and path not in merged:
                merged.append(path)
        return merged

    def _load_forecast_values(self, forecast_path: str | None) -> np.ndarray:
        if not forecast_path:
            return np.array([])
        path = Path(forecast_path)
        if not path.exists():
            return np.array([])
        if path.suffix == ".npy":
            samples = np.load(path)
            return np.mean(samples, axis=0) if samples.ndim > 1 else samples
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            preds = payload.get("final_ensemble_predictions", {}).get("predictions") or payload.get("ensemble_predictions", {}).get("predictions")
            return np.array(preds or [], dtype=float)
        if path.suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                values = [float(row.get("point_forecast") or row.get("prediction") or row.get("cases") or 0) for row in reader]
            return np.array(values, dtype=float)
        return np.array([])

    def _load_task_series(self) -> dict[str, Any]:
        data_path = self.task.get("data_path")
        target_column = self.task.get("target_column")
        date_column = self.task.get("date_column")
        result = {"dates": [], "values": np.array([], dtype=float), "rows": []}
        if not data_path or not target_column:
            return result

        path = Path(str(data_path))
        if not path.exists() or path.suffix.lower() != ".csv":
            return result

        values = []
        dates = []
        rows = []
        with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(row)
                raw = row.get(str(target_column))
                if raw in {None, ""}:
                    continue
                try:
                    values.append(float(raw))
                    dates.append(row.get(str(date_column), "") if date_column else "")
                except ValueError:
                    continue

        result["dates"] = dates
        result["values"] = np.array(values, dtype=float)
        result["rows"] = rows
        return result

    def _forecast_from_task_models(self, values: np.ndarray) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
        horizon = int(self.task.get("horizon", 30))
        if values.size == 0:
            return np.array([]), {}, {}

        forecasts = self._candidate_forecasts(values, horizon)
        if not forecasts:
            return np.array([]), {}, {}

        backtest = self._backtest_models(values)
        weights = self._weights_from_backtest(backtest, forecasts)
        ensemble = np.zeros(horizon, dtype=float)
        for name, forecast in forecasts.items():
            ensemble += weights.get(name, 0.0) * forecast
        ensemble = self._postprocess_forecast(ensemble)

        report = {
            "method": "public_health_baseline_ensemble",
            "candidate_models": list(forecasts.keys()),
            "backtest_mae": backtest,
            "ensemble_weights": weights,
            "target_column": self.task.get("target_column"),
            "date_column": self.task.get("date_column"),
            "notes": "Numerical forecasts are generated by deterministic baseline models, not by the LLM.",
        }
        return ensemble, report, forecasts

    def _candidate_forecasts(self, values: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
        target_name = str(self.task.get("target_column", "")).lower()
        cumulative = "cumul" in target_name or "total" in target_name
        values = np.array(values, dtype=float)
        forecasts: dict[str, np.ndarray] = {}

        forecasts["last_observed"] = np.full(horizon, values[-1], dtype=float)

        lookback = max(1, min(int(self.task.get("lookback", 30)), len(values)))
        recent = values[-lookback:]
        forecasts["recent_mean"] = np.full(horizon, float(np.mean(recent)), dtype=float)

        forecasts["exponential_smoothing"] = np.full(horizon, self._exp_smooth_level(values), dtype=float)

        x = np.arange(len(recent), dtype=float)
        if len(recent) >= 2 and float(np.std(recent)) > 0:
            slope, intercept = np.polyfit(x, recent, 1)
            steps = np.arange(1, horizon + 1, dtype=float)
            damped_steps = np.cumsum(np.power(0.88, steps - 1))
            forecasts["damped_trend"] = values[-1] + float(slope) * damped_steps

        pattern_len = min(7, len(values))
        if pattern_len >= 2:
            pattern = values[-pattern_len:]
            repeats = int(np.ceil(horizon / pattern_len))
            forecasts["recent_pattern"] = np.tile(pattern, repeats)[:horizon]

        if cumulative:
            for name, forecast in list(forecasts.items()):
                forecasts[name] = np.maximum.accumulate(np.maximum(values[-1], forecast))
        else:
            for name, forecast in list(forecasts.items()):
                forecasts[name] = np.maximum(0.0, forecast)
        return forecasts

    def _exp_smooth_level(self, values: np.ndarray, alpha: float = 0.35) -> float:
        level = float(values[0])
        for value in values[1:]:
            level = alpha * float(value) + (1 - alpha) * level
        return max(0.0, level)

    def _backtest_models(self, values: np.ndarray) -> dict[str, float]:
        if len(values) < 5:
            return {}
        holdout = max(1, min(14, len(values) // 3, int(self.task.get("horizon", 30))))
        train = values[:-holdout]
        actual = values[-holdout:]
        if train.size == 0 or actual.size == 0:
            return {}

        scores = {}
        for name, forecast in self._candidate_forecasts(train, holdout).items():
            scores[name] = float(np.mean(np.abs(self._postprocess_forecast(forecast) - actual)))
        return scores

    def _weights_from_backtest(self, backtest: dict[str, float], forecasts: dict[str, np.ndarray]) -> dict[str, float]:
        if not forecasts:
            return {}
        if not backtest:
            equal = 1.0 / len(forecasts)
            return {name: equal for name in forecasts}

        inverse = {}
        for name in forecasts:
            mae = backtest.get(name)
            if mae is None:
                continue
            inverse[name] = 1.0 / max(float(mae), 1e-6)
        total = sum(inverse.values())
        if total <= 0:
            equal = 1.0 / len(forecasts)
            return {name: equal for name in forecasts}
        return {name: inverse.get(name, 0.0) / total for name in forecasts}

    def _postprocess_forecast(self, values: np.ndarray) -> np.ndarray:
        target_name = str(self.task.get("target_column", "")).lower()
        if "cumul" in target_name or "total" in target_name:
            return np.maximum.accumulate(np.maximum(0.0, values))
        return np.maximum(0.0, values)

    def _build_intervals(self, values: np.ndarray, observed_values: np.ndarray) -> dict[str, np.ndarray]:
        if observed_values.size >= 2:
            lookback = max(2, min(int(self.task.get("lookback", 30)), observed_values.size))
            recent = observed_values[-lookback:]
            scale = float(np.std(recent))
        else:
            scale = 0.0
        if scale == 0.0:
            scale = max(0.25, float(np.mean(values)) * 0.2 if values.size else 0.25)
        steps = np.arange(1, len(values) + 1, dtype=float)
        widening = scale * np.sqrt(steps)
        return {"q10": values - 1.28 * widening, "q90": values + 1.28 * widening}

    def _write_model_forecasts(
        self,
        path: Path,
        forecast_dates: list[str],
        model_forecasts: dict[str, np.ndarray],
        ensemble: np.ndarray,
    ) -> None:
        fieldnames = ["step", "date", *model_forecasts.keys(), "ensemble"]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for idx in range(len(ensemble)):
                row = {
                    "step": idx + 1,
                    "date": forecast_dates[idx] if idx < len(forecast_dates) else "",
                    "ensemble": float(ensemble[idx]),
                }
                for name, forecast in model_forecasts.items():
                    row[name] = float(forecast[idx])
                writer.writerow(row)

    def _future_dates(self, observed_dates: list[str], horizon: int) -> list[str]:
        parsed_dates = [self._parse_date(value) for value in observed_dates if value]
        parsed_dates = [value for value in parsed_dates if value is not None]
        if not parsed_dates:
            return ["" for _ in range(horizon)]
        last_date = parsed_dates[-1]
        if len(parsed_dates) >= 2:
            delta = parsed_dates[-1] - parsed_dates[-2]
            if delta.days <= 0:
                delta = timedelta(days=1)
        else:
            delta = timedelta(days=1)
        return [(last_date + delta * idx).date().isoformat() for idx in range(1, horizon + 1)]

    def _parse_date(self, value: str) -> datetime | None:
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(value[:19], fmt)
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None

    def _generate_visualizations(
        self,
        output_path: Path,
        observed: dict[str, Any],
        values: np.ndarray,
        intervals: dict[str, np.ndarray],
        rows: list[dict[str, Any]],
        threshold: Any,
        model_forecasts: dict[str, np.ndarray] | None = None,
        prefer_ebloasci_core: bool = False,
    ) -> tuple[list[str], list[str]]:
        warnings = []
        visualizations = []
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            return [], [f"matplotlib plotting skipped: {exc}"]

        apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes = self._load_ebloasci_plot_helpers()
        if apply_sci_style is not None:
            apply_sci_style()
        else:
            plt.rcParams.update(
                {
                    "figure.dpi": 160,
                    "savefig.dpi": 300,
                    "font.size": 10,
                    "axes.spines.top": False,
                    "axes.spines.right": False,
                    "axes.grid": True,
                    "grid.alpha": 0.22,
                    "axes.titleweight": "bold",
                }
            )
            MODEL_PALETTE = ["#0f4c81", "#c0392b", "#2e7d32", "#b8860b", "#007c89", "#6f5aa7"]
            SCI_COLORS = {"ink": "#1f2933", "primary": "#0f4c81", "secondary": "#c0392b", "accent": "#2e7d32", "gold": "#b8860b", "muted": "#6c757d", "grid": "#d7dde3"}

        observed_values = observed["values"]
        forecast_x = np.arange(len(observed_values), len(observed_values) + len(values))
        observed_x = np.arange(len(observed_values))
        title = str(self.task.get("task_name", "public_health_forecast"))
        target = str(self.task.get("target_column", "target"))
        short_title = self._short_title(title)

        if not prefer_ebloasci_core:
            fig, ax = plt.subplots(figsize=(9, 4.8))
            if observed_values.size:
                ax.plot(observed_x, observed_values, color="#1f4e79", linewidth=2.1, label=f"Observed {target}")
            if model_forecasts:
                light_palette = ["#d8a33f", "#7b9acc", "#7cad7c", "#a98ac1", "#c77f7f"]
                for idx, (name, forecast) in enumerate(model_forecasts.items()):
                    ax.plot(forecast_x, forecast, color=light_palette[idx % len(light_palette)], linewidth=1.1, alpha=0.55, linestyle="--", label=name)
            ax.plot(forecast_x, values, color="#b13f2a", linewidth=2.4, label="Ensemble forecast")
            ax.fill_between(forecast_x, np.maximum(0, intervals["q10"]), np.maximum(0, intervals["q90"]), color="#b13f2a", alpha=0.18, label="Approx. 80% interval")
            if threshold is not None:
                ax.axhline(float(threshold), color="#5a5a5a", linewidth=1.2, linestyle="--", label=f"Risk threshold={threshold}")
            polish_axes(ax, f"{short_title}: Observed vs Forecast", "Time step", target)
            ax.legend(frameon=False, ncol=2)
            visualizations.append(self._save_plot(fig, output_path / "observed_forecast"))

        fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
        steps = np.array([row["step"] for row in rows], dtype=float)
        series_values = np.array([row["point_forecast"] for row in rows], dtype=float)
        interval_width = np.maximum(0.0, intervals["q90"] - intervals["q10"])
        axes[0].plot(steps, series_values, color=SCI_COLORS["secondary"], linewidth=2.3, marker="o", markersize=4.5, label="Point forecast")
        axes[0].fill_between(steps, np.maximum(0.0, intervals["q10"]), np.maximum(0.0, intervals["q90"]), color=SCI_COLORS["secondary"], alpha=0.16, label="Approx. 80% interval")
        if threshold is not None:
            high_mask = series_values >= float(threshold)
            if np.any(high_mask):
                axes[0].scatter(steps[high_mask], series_values[high_mask], color="#b13f2a", s=34, zorder=5, label="Above threshold")
        if threshold is not None:
            axes[0].axhline(float(threshold), color="#222222", linewidth=1.2, linestyle="--", label=f"Risk threshold={threshold}")
        axes[0].legend(frameon=False, ncol=2)
        polish_axes(axes[0], f"{short_title}: Risk Trajectory", "Forecast step", "Point forecast")
        axes[1].bar(steps, interval_width, color=SCI_COLORS["gold"], alpha=0.7)
        polish_axes(axes[1], "Forecast Uncertainty Width", "Forecast step", "q90 - q10")
        visualizations.append(self._save_plot(fig, output_path / "forecast_risk_trajectory"))

        daily_cumulative_path = self._plot_daily_and_cumulative_forecast(output_path, rows, threshold, plt, polish_axes, SCI_COLORS)
        if daily_cumulative_path:
            visualizations.append(daily_cumulative_path)

        overview_path = self._plot_surveillance_overview(output_path, observed, plt)
        if overview_path:
            visualizations.append(overview_path)
        else:
            warnings.append("surveillance overview skipped because no task data were available")

        context_alignment_path = self._plot_context_alignment(output_path, observed, plt)
        if context_alignment_path:
            visualizations.append(context_alignment_path)

        return visualizations, warnings

    def _plot_daily_and_cumulative_forecast(
        self,
        output_path: Path,
        rows: list[dict[str, Any]],
        threshold: Any,
        plt: Any,
        polish_axes: Any,
        colors: dict[str, str],
    ) -> str:
        if not rows:
            return ""
        steps = np.array([int(row["step"]) for row in rows], dtype=int)
        daily = np.array([float(row["point_forecast"]) for row in rows], dtype=float)
        daily_q10 = np.array([float(row["q10"]) for row in rows], dtype=float)
        daily_q90 = np.array([float(row["q90"]) for row in rows], dtype=float)
        cumulative = np.array([float(row["cumulative_forecast"]) for row in rows], dtype=float)
        cumulative_q10 = np.array([float(row["cumulative_q10"]) for row in rows], dtype=float)
        cumulative_q90 = np.array([float(row["cumulative_q90"]) for row in rows], dtype=float)
        dates = [str(row.get("date", "")) for row in rows]
        primary = colors.get("primary", "#0f4c81")
        secondary = colors.get("secondary", "#b13f2a")
        muted = colors.get("muted", "#6c757d")

        fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.4]})
        bar_colors = np.where(daily >= float(threshold), secondary, primary) if threshold is not None else primary
        axes[0].bar(steps, daily, color=bar_colors, alpha=0.78, label="Daily forecast")
        axes[0].fill_between(steps, daily_q10, daily_q90, color=secondary, alpha=0.14, label="Daily q10-q90")
        if threshold is not None:
            axes[0].axhline(float(threshold), color=muted, linestyle="--", linewidth=1.2, label=f"Risk threshold={threshold}")
        axes[0].legend(frameon=False, ncol=2, loc="upper right")
        polish_axes(axes[0], "Daily Forecasted Incident Cases", "", "Incident cases")

        axes[1].plot(steps, cumulative, color=secondary, linewidth=2.6, marker="o", markersize=4.0, label="Cumulative forecast")
        axes[1].fill_between(steps, cumulative_q10, cumulative_q90, color=secondary, alpha=0.15, label="Cumulative q10-q90")
        axes[1].legend(frameon=False, loc="upper left")
        polish_axes(axes[1], "Projected Cumulative Cases Across Forecast Horizon", "Forecast step", "Cumulative cases")

        tick_count = min(8, len(steps))
        if tick_count > 0:
            tick_idx = np.linspace(0, len(steps) - 1, tick_count, dtype=int)
            axes[1].set_xticks(steps[tick_idx])
            if any(dates):
                axes[1].set_xticklabels([dates[idx] for idx in tick_idx], rotation=25, ha="right")
        fig.tight_layout()
        return self._save_plot(fig, output_path / "daily_and_cumulative_forecast")

    def _plot_surveillance_overview(self, output_path: Path, observed: dict[str, Any], plt: Any) -> str:
        rows = observed.get("rows") or []
        if not rows:
            return ""
        target = str(self.task.get("target_column", "target"))
        candidate_columns = [
            target,
            "active_cases",
            "new_deaths",
            "deaths",
            "intervention_index",
            "mobility_index",
            "behavior_response_index",
            "reporting_intensity_index",
            "flight_volume",
        ]
        series = []
        for column in candidate_columns:
            values = []
            for row in rows:
                raw = row.get(column)
                if raw in {None, ""}:
                    continue
                try:
                    values.append(float(raw))
                except ValueError:
                    values = []
                    break
            if values:
                series.append((column, np.array(values, dtype=float)))
            if len(series) >= 3:
                break
        if not series:
            return ""

        target_series = series[0]
        covariates = series[1:]
        fig, axes = plt.subplots(3 if covariates else 2, 1, figsize=(9, 7.2 if covariates else 5.2), sharex=True)
        if not isinstance(axes, (list, np.ndarray)):
            axes = [axes]
        elif isinstance(axes, np.ndarray):
            axes = axes.tolist()

        axes[0].plot(np.arange(len(target_series[1])), target_series[1], linewidth=2.2, color="#1f4e79")
        axes[0].set_ylabel(target_series[0])
        axes[0].set_title(f"{self._short_title(self.task.get('task_name', 'public_health'))}: Surveillance Overview")

        if covariates:
            palette = ["#b13f2a", "#2f7f6f", "#8064a2"]
            for idx, (column, values) in enumerate(covariates):
                scaled = self._scale_for_overlay(values)
                axes[1].plot(np.arange(len(scaled)), scaled, linewidth=1.9, color=palette[idx % len(palette)], label=column)
            axes[1].set_ylabel("Scaled covariates")
            axes[1].legend(frameon=False, ncol=2, loc="upper left")
            change_axis = axes[2]
        else:
            change_axis = axes[1]
        target_delta = np.diff(target_series[1], prepend=target_series[1][0])
        bar_colors = np.where(target_delta >= 0, "#b13f2a", "#2f7f6f")
        change_axis.bar(np.arange(len(target_delta)), target_delta, color=bar_colors, alpha=0.72)
        change_axis.axhline(0.0, color="#4d4d4d", linewidth=1.0)
        change_axis.set_ylabel("Delta")
        change_axis.set_xlabel("Observed time step")
        return self._save_plot(fig, output_path / "surveillance_overview")

    def _plot_context_alignment(self, output_path: Path, observed: dict[str, Any], plt: Any) -> str:
        rows = observed.get("rows") or []
        if not rows:
            return ""
        target_column = str(self.task.get("target_column", "target"))
        preferred_covariates = ["intervention_index", "mobility_index", "behavior_response_index", "reporting_intensity_index"]

        target_values = self._extract_numeric_column(rows, target_column)
        if target_values.size == 0:
            return ""

        selected_name = ""
        selected_values = np.array([], dtype=float)
        for covariate in preferred_covariates:
            selected_values = self._extract_numeric_column(rows, covariate)
            if selected_values.size == target_values.size and selected_values.size > 0:
                selected_name = covariate
                break
        if selected_values.size == 0:
            return ""

        x = np.arange(len(target_values))
        scaled_covariate = self._scale_for_overlay(selected_values)
        fig, axes = plt.subplots(2, 1, figsize=(8.8, 6.0), gridspec_kw={"height_ratios": [2.0, 1.4]})
        axes[0].plot(x, target_values, color="#1f4e79", linewidth=2.3, marker="o", markersize=4.4, label="Cases")
        second = axes[0].twinx()
        second.plot(x, scaled_covariate, color="#b13f2a", linewidth=2.0, linestyle="--", marker="s", markersize=3.8, label=selected_name)
        axes[0].set_ylabel(self._target_axis_label())
        second.set_ylabel(f"Scaled {selected_name}")
        axes[0].set_title("Cases And Context Indicator")
        lines1, labels1 = axes[0].get_legend_handles_labels()
        lines2, labels2 = second.get_legend_handles_labels()
        axes[0].legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left")

        scatter = axes[1].scatter(selected_values, target_values, c=x, cmap="viridis", s=46, alpha=0.82, edgecolors="white", linewidths=0.5)
        if len(target_values) >= 2 and np.std(selected_values) > 0:
            slope, intercept = np.polyfit(selected_values, target_values, 1)
            xs = np.linspace(float(np.min(selected_values)), float(np.max(selected_values)), 40)
            axes[1].plot(xs, intercept + slope * xs, color="#4d4d4d", linewidth=1.6, linestyle=":")
        axes[1].set_title("Cross-Sectional Association")
        axes[1].set_xlabel(selected_name)
        axes[1].set_ylabel(self._target_axis_label())
        cbar = fig.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.set_label("Observation order")
        return self._save_plot(fig, output_path / f"cases_vs_{selected_name}")

    def _extract_numeric_column(self, rows: list[dict[str, Any]], column: str) -> np.ndarray:
        values = []
        for row in rows:
            raw = row.get(column)
            if raw in {None, ""}:
                return np.array([], dtype=float)
            try:
                values.append(float(raw))
            except Exception:
                return np.array([], dtype=float)
        return np.array(values, dtype=float)

    def _target_axis_label(self) -> str:
        target = str(self.task.get("target_column", "target")).lower()
        if "case" in target:
            if "cumul" in target or "total" in target:
                return "Cumulative cases"
            return "Incident cases"
        return str(self.task.get("target_column", "target")).replace("_", " ")

    def _load_ebloasci_plot_helpers(self):
        ebloasci_path = Path(__file__).resolve().parents[2] / "ebloasci_core"
        if str(ebloasci_path) not in sys.path:
            sys.path.append(str(ebloasci_path))
        try:
            from utils.plot_style import apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes

            return apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes
        except Exception:
            return None, None, None, lambda ax, title=None, xlabel=None, ylabel=None: (
                ax.set_title(title) if title else None,
                ax.set_xlabel(xlabel) if xlabel is not None else None,
                ax.set_ylabel(ylabel) if ylabel is not None else None,
            )

    def _save_plot(self, fig: Any, path_without_suffix: Path) -> str:
        png_path = path_without_suffix.with_suffix(".png")
        pdf_path = path_without_suffix.with_suffix(".pdf")
        fig.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig.savefig(png_path, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        fig.clear()
        return str(png_path)

    def _short_title(self, raw_title: str) -> str:
        cleaned = str(raw_title).replace("_", " ").strip()
        if len(cleaned) <= 42:
            return cleaned
        return cleaned[:39].rstrip() + "..."

    def _scale_for_overlay(self, values: np.ndarray) -> np.ndarray:
        arr = np.array(values, dtype=float)
        if arr.size == 0:
            return arr
        minimum = float(np.min(arr))
        maximum = float(np.max(arr))
        if maximum - minimum < 1e-9:
            return np.zeros_like(arr)
        return (arr - minimum) / (maximum - minimum)
