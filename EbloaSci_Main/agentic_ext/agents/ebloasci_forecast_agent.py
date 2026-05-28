from __future__ import annotations

import csv
import json
import logging
import os
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import write_json

logger = logging.getLogger(__name__)
logging.getLogger("fontTools").setLevel(logging.ERROR)
logging.getLogger("fontTools.subset").setLevel(logging.ERROR)


class EbloaSciPublicHealthForecastAgent:
    """A lightweight EbloaSci forecaster for ebola virus disease datasets.

    This agent keeps numerical forecasting deterministic and tool-based. It
    mirrors the EbloaSci shape of outputs without requiring the full
    LangGraph workflow for very short outbreak datasets.
    """

    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def _curated_public_health_mode(self) -> bool:
        return str(self.task.get("task_domain", "")).lower() == "public_health"

    def run(
        self,
        output_dir: str,
        series_override: dict[str, Any] | None = None,
        test_series_override: dict[str, Any] | None = None,
        slice_metadata: dict[str, Any] | None = None,
        strategy_override: dict[str, Any] | None = None,
        generate_visualizations: bool = True,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        self.strategy = strategy_override or {}
        series = self._coerce_series(series_override) if series_override is not None else self._load_series()
        test_series = self._coerce_series(test_series_override) if test_series_override is not None else None
        values = series["values"]
        horizon = int(test_series["values"].size) if test_series and test_series["values"].size else int(self.task.get("horizon", 30))
        if values.size == 0:
            raise ValueError("No numeric target values available for EbloaSci public-health forecast.")

        self._series_cache = series
        modeling_values = self._modeling_values(values)
        individual_model = self._candidate_forecasts(modeling_values, horizon, series_payload=series)
        backtest = self._backtest(modeling_values)
        individual = self._restore_target_space(individual_model, values[-1] if values.size else 0.0)
        self_correction = self._load_self_correction(output_path)
        weights = self._weights(backtest, individual)
        weights = self._apply_self_correction_weights(weights, self_correction)
        ensemble = np.zeros(horizon, dtype=float)
        for name, forecast in individual.items():
            ensemble += weights.get(name, 0.0) * forecast
        ensemble = self._postprocess(ensemble)
        ensemble = self._apply_self_correction_forecast(ensemble, self_correction)
        actual_test = test_series["values"] if test_series else np.array([], dtype=float)
        test_metrics = self._test_metrics(individual, ensemble, actual_test)
        evaluation_horizons = self._evaluation_horizons(int(actual_test.size) if actual_test.size else horizon)
        horizon_test_metrics = self._horizon_metrics(individual, ensemble, actual_test, evaluation_horizons)
        rolling_origin_metrics = self._rolling_origin_metrics(values, series, evaluation_horizons)

        intervals = self._intervals(values, individual, ensemble)
        intervals = self._apply_self_correction_intervals(intervals, self_correction)
        forecast_dates = self._future_dates(series["dates"], horizon)
        point_forecast_path = output_path / "ebloasci_point_forecast.csv"
        model_forecasts_path = output_path / "ebloasci_model_forecasts.csv"
        self._write_point_forecast(point_forecast_path, forecast_dates, ensemble, intervals)
        self._write_model_forecasts(model_forecasts_path, forecast_dates, individual, ensemble)
        visualizations = []
        if generate_visualizations:
            visualizations = self._plot(output_path, series, test_series, individual, ensemble, intervals, backtest, horizon_test_metrics, rolling_origin_metrics)
        selected_models = list(individual.keys())
        logger.info(f"EbloaSci public-health core selected models: {selected_models}")
        for model_name in selected_models:
            if model_name in test_metrics:
                metrics = test_metrics[model_name]
                logger.info(
                    f"{model_name} - MSE: {metrics['mse']:.4f}, "
                    f"MAE: {metrics['mae']:.4f}, MAPE: {metrics['mape']:.2f}%"
                )
        if "ensemble" in test_metrics:
            metrics = test_metrics["ensemble"]
            logger.info(
                f"Ensemble - MSE: {metrics['mse']:.4f}, "
                f"MAE: {metrics['mae']:.4f}, MAPE: {metrics['mape']:.2f}%"
            )
        if "ensemble" in horizon_test_metrics:
            horizon_text = ", ".join(
                f"{h}={vals.get('mae', np.nan):.3f}"
                for h, vals in horizon_test_metrics["ensemble"].items()
            )
            logger.info(f"Ensemble horizon MAE ({'test'}): {horizon_text}")
        elif "ensemble" in rolling_origin_metrics:
            horizon_text = ", ".join(
                f"{h}={vals.get('mae', np.nan):.3f}"
                for h, vals in rolling_origin_metrics["ensemble"].items()
            )
            logger.info(f"Ensemble horizon MAE ({'rolling-origin'}): {horizon_text}")

        report = {
            "method": "ebloasci_public_health_core",
            "task_name": self.task.get("task_name"),
            "target_column": self.task.get("target_column"),
            "date_column": self.task.get("date_column"),
            "slice_metadata": slice_metadata or {},
            "model_strategy": self.strategy,
            "candidate_models": selected_models,
            "selected_models": selected_models,
            "backtest_mae": backtest,
            "model_validation_metrics": {name: {"mae": float(score)} for name, score in backtest.items()},
            "test_metrics": test_metrics,
            "horizon_test_metrics": horizon_test_metrics,
            "rolling_origin_metrics": rolling_origin_metrics,
            "model_test_metrics": test_metrics,
            "ensemble_weights": weights,
            "self_correction": self_correction,
            "point_forecast_path": str(point_forecast_path),
            "model_forecasts_path": str(model_forecasts_path),
            "validation_report_path": str(output_path / "ebloasci_validation_report.json"),
            "visualizations": visualizations,
            "notes": "EbloaSci deterministic model ensemble. LLMs are not used to create numeric forecasts.",
        }
        write_json(
            output_path / "ebloasci_validation_report.json",
            {
                "slice_metadata": slice_metadata or {},
                "model_strategy": self.strategy,
                "candidate_models": selected_models,
                "selected_models": selected_models,
                "backtest_mae": backtest,
                "test_metrics": test_metrics,
                "horizon_test_metrics": horizon_test_metrics,
                "rolling_origin_metrics": rolling_origin_metrics,
                "model_validation_metrics": {name: {"mae": float(score)} for name, score in backtest.items()},
                "ensemble_weights": weights,
                "self_correction": self_correction,
                "validation_visualizations": [
                    str(output_path / "validation_model_performance.png"),
                    str(output_path / "validation_cv_scores.png"),
                    str(output_path / "horizon_error_profile.png"),
                ],
            },
        )
        write_json(output_path / "ebloasci_forecast_report.json", report)
        return report

    def _coerce_series(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        if not payload:
            return {"dates": [], "values": np.array([], dtype=float), "rows": []}
        values = np.array(payload.get("values", []), dtype=float)
        dates = [str(value) for value in payload.get("dates", [])]
        rows = payload.get("rows") or []
        return {"dates": dates, "values": values, "rows": rows}

    def _load_series(self) -> dict[str, Any]:
        data_path = Path(str(self.task.get("data_path", "")))
        target_column = str(self.task.get("target_column", ""))
        date_column = str(self.task.get("date_column", ""))
        dates: list[str] = []
        values: list[float] = []
        rows: list[dict[str, str]] = []
        if not data_path.exists():
            return {"dates": dates, "values": np.array([], dtype=float), "rows": rows}
        with data_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(row)
                raw = row.get(target_column)
                if raw in {None, ""}:
                    continue
                try:
                    values.append(float(raw))
                    dates.append(row.get(date_column, "") if date_column else "")
                except ValueError:
                    continue
        return {"dates": dates, "values": np.array(values, dtype=float), "rows": rows}

    def _candidate_forecasts(self, values: np.ndarray, horizon: int, series_payload: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        forecasts: dict[str, np.ndarray] = {
            "RandomWalk": self._random_walk(values, horizon),
            "ExponentialSmoothing": self._exponential_smoothing(values, horizon),
            "MovingAverage": self._moving_average(values, horizon),
        }
        arima = self._arima(values, horizon)
        if arima is not None:
            forecasts = {"ARIMA": arima, **forecasts}
        trend = self._damped_trend(values, horizon)
        if trend is not None:
            forecasts["DampedTrend"] = trend
        exogenous_forecasts = self._exogenous_forecasts(series_payload or {"values": values, "rows": []}, horizon)
        forecasts.update(exogenous_forecasts)
        filtered = self._apply_model_strategy(forecasts)
        return {name: self._postprocess(forecast, cumulative_mode=False) for name, forecast in filtered.items()}

    def _apply_model_strategy(self, forecasts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        strategy = getattr(self, "strategy", {}) or {}
        allowed = {str(item) for item in strategy.get("candidate_model_families", []) if str(item).strip()}
        excluded = {str(item) for item in strategy.get("excluded_model_families", []) if str(item).strip()}
        if not allowed and not excluded:
            return forecasts
        filtered = {
            name: values
            for name, values in forecasts.items()
            if (not allowed or name in allowed) and name not in excluded
        }
        return filtered or forecasts

    def _modeling_values(self, values: np.ndarray) -> np.ndarray:
        arr = np.array(values, dtype=float)
        if self._is_cumulative_target():
            arr = np.diff(arr, prepend=0.0)
            arr[0] = max(0.0, values[0]) if values.size else 0.0
            arr = np.maximum(0.0, arr)
        return arr

    def _restore_target_space(self, forecasts: dict[str, np.ndarray], last_observed_target: float) -> dict[str, np.ndarray]:
        if not self._is_cumulative_target():
            return forecasts
        restored: dict[str, np.ndarray] = {}
        baseline = max(0.0, float(last_observed_target))
        for name, forecast in forecasts.items():
            restored[name] = baseline + np.cumsum(np.maximum(0.0, np.array(forecast, dtype=float)))
        return restored

    def _arima(self, values: np.ndarray, horizon: int) -> np.ndarray | None:
        if values.size < 8:
            return None
        try:
            from statsmodels.tsa.arima.model import ARIMA

            order = (1, 1, 1) if not self._is_cumulative_target() else (1, 0, 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ARIMA(values, order=order)
                fitted = model.fit()
            return np.array(fitted.forecast(steps=horizon), dtype=float)
        except Exception:
            return None

    def _random_walk(self, values: np.ndarray, horizon: int) -> np.ndarray:
        if values.size < 2:
            return np.full(horizon, values[-1] if values.size else 0.0, dtype=float)
        recent_diffs = np.diff(values[-min(7, values.size) :])
        drift = float(np.median(recent_diffs)) if recent_diffs.size else 0.0
        damped_steps = np.cumsum(np.power(0.85, np.arange(horizon)))
        return values[-1] + drift * damped_steps

    def _exponential_smoothing(self, values: np.ndarray, horizon: int, alpha: float = 0.35) -> np.ndarray:
        level = float(values[0])
        for value in values[1:]:
            level = alpha * float(value) + (1 - alpha) * level
        return np.full(horizon, level, dtype=float)

    def _moving_average(self, values: np.ndarray, horizon: int) -> np.ndarray:
        window = max(1, min(int(self.task.get("lookback", 30)), values.size))
        return np.full(horizon, float(np.mean(values[-window:])), dtype=float)

    def _damped_trend(self, values: np.ndarray, horizon: int) -> np.ndarray | None:
        window = max(2, min(int(self.task.get("lookback", 30)), values.size))
        recent = values[-window:]
        if recent.size < 2 or float(np.std(recent)) == 0.0:
            return None
        x = np.arange(recent.size, dtype=float)
        slope, _ = np.polyfit(x, recent, 1)
        damped_steps = np.cumsum(np.power(0.88, np.arange(horizon)))
        return values[-1] + float(slope) * damped_steps

    def _backtest(self, values: np.ndarray) -> dict[str, float]:
        if values.size < 5:
            return {}
        holdout = max(1, min(14, values.size // 3, int(self.task.get("horizon", 30))))
        train = values[:-holdout]
        actual = values[-holdout:]
        scores: dict[str, float] = {}
        train_payload = {
            "values": train,
            "dates": [],
            "rows": [],
        }
        if hasattr(self, "_series_cache") and self._series_cache:
            train_payload = self._truncate_series(self._series_cache, len(train))
        for name, forecast in self._candidate_forecasts(train, holdout, series_payload=train_payload).items():
            scores[name] = float(np.mean(np.abs(forecast[:holdout] - actual)))
        return scores

    def _weights(self, backtest: dict[str, float], forecasts: dict[str, np.ndarray]) -> dict[str, float]:
        if not forecasts:
            return {}
        if not backtest:
            equal = 1.0 / len(forecasts)
            return {name: equal for name in forecasts}
        fallback_mae = float(np.median(list(backtest.values()))) if backtest else 1.0
        inv = {name: 1.0 / max(backtest.get(name, fallback_mae), 1e-6) for name in forecasts}
        total = sum(inv.values())
        if total <= 0:
            equal = 1.0 / len(forecasts)
            return {name: equal for name in forecasts}
        return {name: inv[name] / total for name in forecasts}

    def _load_self_correction(self, output_path: Path) -> dict[str, Any]:
        path = output_path / "self_correction_params.json"
        if not path.exists():
            return {"enabled": False, "reason": "No self-correction parameters found."}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"enabled": False, "reason": f"Failed to read self-correction parameters: {exc}"}
        if not isinstance(payload, dict):
            return {"enabled": False, "reason": "Invalid self-correction parameter payload."}
        return payload

    def _apply_self_correction_weights(self, weights: dict[str, float], correction: dict[str, Any]) -> dict[str, float]:
        if not correction.get("enabled"):
            return weights
        hints = correction.get("model_weight_hints") or {}
        if not isinstance(hints, dict):
            return weights
        overlap = {name: float(hints[name]) for name in weights if name in hints}
        if not overlap:
            return weights
        hint_total = sum(max(0.0, value) for value in overlap.values())
        if hint_total <= 0:
            return weights
        normalized_hints = {name: max(0.0, value) / hint_total for name, value in overlap.items()}
        blend = min(0.45, max(0.10, float(correction.get("matched_points", 1)) / 20.0))
        updated = {}
        for name, value in weights.items():
            updated[name] = (1.0 - blend) * float(value) + blend * normalized_hints.get(name, float(value))
        total = sum(updated.values())
        return {name: value / total for name, value in updated.items()} if total > 0 else weights

    def _apply_self_correction_forecast(self, forecast: np.ndarray, correction: dict[str, Any]) -> np.ndarray:
        if not correction.get("enabled"):
            return forecast
        scale = float(correction.get("multiplicative_scale", 1.0))
        bias = float(correction.get("additive_bias", 0.0))
        corrected = np.array(forecast, dtype=float) * scale + bias
        return self._postprocess(corrected)

    def _apply_self_correction_intervals(self, intervals: dict[str, np.ndarray], correction: dict[str, Any]) -> dict[str, np.ndarray]:
        if not correction.get("enabled"):
            return intervals
        scale = float(correction.get("multiplicative_scale", 1.0))
        bias = float(correction.get("additive_bias", 0.0))
        inflation = max(1.0, float(correction.get("interval_inflation", 1.0)))
        q10 = np.array(intervals["q10"], dtype=float) * scale + bias
        q90 = np.array(intervals["q90"], dtype=float) * scale + bias
        center = (q10 + q90) / 2.0
        half_width = np.maximum(0.0, (q90 - q10) / 2.0) * inflation
        return {"q10": self._postprocess(center - half_width), "q90": self._postprocess(center + half_width)}

    def _test_metrics(
        self,
        individual: dict[str, np.ndarray],
        ensemble: np.ndarray,
        actual: np.ndarray,
    ) -> dict[str, dict[str, float]]:
        if actual.size == 0:
            return {}
        metrics = {name: self._metric_bundle(forecast[: actual.size], actual) for name, forecast in individual.items()}
        metrics["ensemble"] = self._metric_bundle(ensemble[: actual.size], actual)
        return metrics

    def _metric_bundle(self, forecast: np.ndarray, actual: np.ndarray) -> dict[str, float]:
        error = np.array(forecast, dtype=float) - np.array(actual, dtype=float)
        abs_actual = np.where(np.abs(actual) >= 1.0, np.abs(actual), 1.0)
        return {
            "mse": float(np.mean(np.square(error))),
            "mae": float(np.mean(np.abs(error))),
            "mape": float(np.mean(np.abs(error) / abs_actual) * 100.0),
        }

    def _evaluation_horizons(self, max_horizon: int) -> list[int]:
        if max_horizon <= 0:
            return []
        candidates = [1, 3, 7, 14, 30, max_horizon]
        horizons = sorted({int(value) for value in candidates if 1 <= int(value) <= max_horizon})
        return horizons

    def _horizon_metrics(
        self,
        individual: dict[str, np.ndarray],
        ensemble: np.ndarray,
        actual: np.ndarray,
        horizons: list[int],
    ) -> dict[str, dict[str, dict[str, float]]]:
        if actual.size == 0 or not horizons:
            return {}
        metrics: dict[str, dict[str, dict[str, float]]] = {}
        for model_name, forecast in {**individual, "ensemble": ensemble}.items():
            model_metrics: dict[str, dict[str, float]] = {}
            for horizon in horizons:
                if horizon <= len(actual) and horizon <= len(forecast):
                    model_metrics[f"h{horizon}"] = self._metric_bundle(forecast[:horizon], actual[:horizon])
            if model_metrics:
                metrics[model_name] = model_metrics
        return metrics

    def _rolling_origin_metrics(
        self,
        target_values: np.ndarray,
        series_payload: dict[str, Any],
        horizons: list[int],
    ) -> dict[str, dict[str, dict[str, float]]]:
        values = np.array(target_values, dtype=float)
        if values.size < 8 or not horizons:
            return {}
        max_horizon = max(horizons)
        last_origin = len(values) - max_horizon
        min_train = max(5, min(max_horizon + 1, len(values) // 2))
        if last_origin <= min_train:
            return {}

        origin_count = min(4, max(1, last_origin - min_train + 1))
        origins = sorted(set(np.linspace(min_train, last_origin, num=origin_count, dtype=int).tolist()))
        pool: dict[str, dict[str, dict[str, list[float]]]] = {}
        previous_cache = getattr(self, "_series_cache", None)

        try:
            for origin in origins:
                train_target = values[:origin]
                actual = values[origin : origin + max_horizon]
                if train_target.size < 5 or actual.size == 0:
                    continue
                modeling_train = self._modeling_values(train_target)
                train_payload = self._truncate_series(series_payload, origin)
                self._series_cache = train_payload
                local_forecasts_model = self._candidate_forecasts(modeling_train, max_horizon, series_payload=train_payload)
                local_backtest = self._backtest(modeling_train)
                local_forecasts = self._restore_target_space(local_forecasts_model, train_target[-1] if train_target.size else 0.0)
                local_weights = self._weights(local_backtest, local_forecasts)
                local_ensemble = np.zeros(max_horizon, dtype=float)
                for name, forecast in local_forecasts.items():
                    local_ensemble += local_weights.get(name, 0.0) * forecast
                local_ensemble = self._postprocess(local_ensemble)

                for model_name, forecast in {**local_forecasts, "ensemble": local_ensemble}.items():
                    model_pool = pool.setdefault(model_name, {})
                    for horizon in horizons:
                        if horizon <= len(actual) and horizon <= len(forecast):
                            horizon_key = f"h{horizon}"
                            bundle = self._metric_bundle(forecast[:horizon], actual[:horizon])
                            horizon_pool = model_pool.setdefault(horizon_key, {"mse": [], "mae": [], "mape": []})
                            for metric_name, metric_value in bundle.items():
                                horizon_pool[metric_name].append(float(metric_value))
        finally:
            self._series_cache = previous_cache

        aggregated: dict[str, dict[str, dict[str, float]]] = {}
        for model_name, model_pool in pool.items():
            aggregated[model_name] = {}
            for horizon_key, metric_pool in model_pool.items():
                aggregated[model_name][horizon_key] = {
                    metric_name: float(np.mean(metric_values))
                    for metric_name, metric_values in metric_pool.items()
                    if metric_values
                }
        return aggregated

    def _intervals(self, observed: np.ndarray, forecasts: dict[str, np.ndarray], ensemble: np.ndarray) -> dict[str, np.ndarray]:
        matrix = np.vstack(list(forecasts.values())) if forecasts else ensemble.reshape(1, -1)
        q10 = np.quantile(matrix, 0.10, axis=0)
        q90 = np.quantile(matrix, 0.90, axis=0)
        residual_scale = float(np.std(np.diff(observed[-min(14, observed.size) :]))) if observed.size >= 3 else 0.0
        widening = residual_scale * np.sqrt(np.arange(1, ensemble.size + 1))
        return {"q10": self._postprocess(q10 - 0.35 * widening), "q90": self._postprocess(q90 + 0.35 * widening)}

    def _write_point_forecast(self, path: Path, dates: list[str], ensemble: np.ndarray, intervals: dict[str, np.ndarray]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["step", "date", "point_forecast", "q10", "q50", "q90"])
            writer.writeheader()
            for idx, value in enumerate(ensemble):
                writer.writerow(
                    {
                        "step": idx + 1,
                        "date": dates[idx] if idx < len(dates) else "",
                        "point_forecast": float(value),
                        "q10": float(intervals["q10"][idx]),
                        "q50": float(value),
                        "q90": float(intervals["q90"][idx]),
                    }
                )

    def _write_model_forecasts(
        self,
        path: Path,
        dates: list[str],
        individual: dict[str, np.ndarray],
        ensemble: np.ndarray,
    ) -> None:
        fieldnames = ["step", "date", *individual.keys(), "ensemble"]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for idx in range(ensemble.size):
                row = {"step": idx + 1, "date": dates[idx] if idx < len(dates) else "", "ensemble": float(ensemble[idx])}
                for name, forecast in individual.items():
                    row[name] = float(forecast[idx])
                writer.writerow(row)

    def _plot(
        self,
        output_path: Path,
        series: dict[str, Any],
        test_series: dict[str, Any] | None,
        individual: dict[str, np.ndarray],
        ensemble: np.ndarray,
        intervals: dict[str, np.ndarray],
        backtest: dict[str, float],
        horizon_test_metrics: dict[str, dict[str, dict[str, float]]],
        rolling_origin_metrics: dict[str, dict[str, dict[str, float]]],
    ) -> list[str]:
        self._series_cache = series
        try:
            return self._plot_fallback(output_path, series, test_series, individual, ensemble, intervals, backtest, horizon_test_metrics, rolling_origin_metrics)
        except ModuleNotFoundError as exc:
            logger.warning(f"Skipping forecast visualizations because plotting dependency is unavailable: {exc}")
            return []

    def _select_display_models(self, individual: dict[str, np.ndarray], backtest: dict[str, float], max_models: int = 3) -> list[str]:
        if not individual:
            return []
        if backtest:
            ranked = sorted(individual.keys(), key=lambda name: (backtest.get(name, float("inf")), name))
            return ranked[:max_models]
        return list(individual.keys())[:max_models]

    def _plot_public_health_comparison(
        self,
        output_path: Path,
        series: dict[str, Any],
        test_series: dict[str, Any] | None,
        individual: dict[str, np.ndarray],
        ensemble: np.ndarray,
        backtest: dict[str, float],
    ) -> str:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes = self._load_ebloasci_plot_helpers()
        if apply_sci_style is not None:
            apply_sci_style()
        observed = np.array(series.get("values", []), dtype=float)
        test_values = np.array((test_series or {}).get("values", []), dtype=float)
        observed_x = np.arange(len(observed))
        test_x = np.arange(len(observed), len(observed) + len(test_values))
        forecast_x = np.arange(len(observed), len(observed) + len(ensemble))
        display_models = self._select_display_models(individual, backtest, max_models=3)

        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        if observed.size:
            ax.plot(observed_x, observed, color=SCI_COLORS["ink"], linewidth=2.3, label="Observed history")
        if test_values.size:
            ax.plot(test_x, test_values, color=SCI_COLORS["accent"], linewidth=2.2, marker="o", markersize=4.2, label="Held-out observations")

        for idx, model_name in enumerate(display_models):
            forecast = np.array(individual[model_name], dtype=float)
            ax.plot(
                forecast_x[: len(forecast)],
                forecast,
                linestyle=(0, (4, 2)),
                color=MODEL_PALETTE[idx % len(MODEL_PALETTE)],
                linewidth=1.8,
                alpha=0.9,
                label=model_name,
            )

        ax.plot(forecast_x, ensemble, color=SCI_COLORS["secondary"], linewidth=3.0, marker="o", markersize=4.8, label="Ensemble")
        if len(forecast_x) > 0:
            ax.axvline(forecast_x[0], color=SCI_COLORS["muted"], linestyle=":", linewidth=1.6)

        title = "Forecast Comparison (Top Models)"
        ylabel = str(self.task.get("target_column", "target")).replace("_", " ")
        polish_axes(ax, title, "Time step", ylabel)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
        fig.tight_layout()
        return self._save(fig, output_path / "forecast_comparison")

    def _plot_public_health_ensemble(
        self,
        output_path: Path,
        series: dict[str, Any],
        test_series: dict[str, Any] | None,
        individual: dict[str, np.ndarray],
        ensemble: np.ndarray,
        intervals: dict[str, np.ndarray],
        backtest: dict[str, float],
    ) -> str:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes = self._load_ebloasci_plot_helpers()
        if apply_sci_style is not None:
            apply_sci_style()

        observed = np.array(series.get("values", []), dtype=float)
        test_values = np.array((test_series or {}).get("values", []), dtype=float)
        observed_x = np.arange(len(observed))
        test_x = np.arange(len(observed), len(observed) + len(test_values))
        forecast_x = np.arange(len(observed), len(observed) + len(ensemble))
        display_models = self._select_display_models(individual, backtest, max_models=2)
        ylabel = self._series_axis_label()

        fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]})
        axes[0].plot(observed_x, observed, color=SCI_COLORS["ink"], linewidth=2.4, label="Observed history")
        if test_values.size:
            axes[0].plot(test_x, test_values, color=SCI_COLORS["accent"], linewidth=2.2, marker="o", markersize=4.2, label="Held-out observations")
        for idx, model_name in enumerate(display_models):
            forecast = np.array(individual[model_name], dtype=float)
            axes[0].plot(
                forecast_x[: len(forecast)],
                forecast,
                linestyle=(0, (4, 2)),
                color=MODEL_PALETTE[idx % len(MODEL_PALETTE)],
                linewidth=1.7,
                alpha=0.8,
                label=model_name,
            )
        axes[0].plot(forecast_x, ensemble, color=SCI_COLORS["secondary"], linewidth=3.0, marker="o", markersize=4.6, label="Ensemble")
        axes[0].fill_between(
            forecast_x,
            np.maximum(0.0, np.array(intervals["q10"], dtype=float)),
            np.maximum(0.0, np.array(intervals["q90"], dtype=float)),
            color=SCI_COLORS["secondary"],
            alpha=0.14,
            label="Approx. 80% interval",
        )
        if len(forecast_x) > 0:
            axes[0].axvline(forecast_x[0], color=SCI_COLORS["muted"], linestyle=":", linewidth=1.4)
        polish_axes(axes[0], "Short-Horizon Ensemble Forecast", "Forecast step", ylabel)
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)

        interval_width = np.maximum(0.0, np.array(intervals["q90"], dtype=float) - np.array(intervals["q10"], dtype=float))
        axes[1].bar(np.arange(1, len(interval_width) + 1), interval_width, color=SCI_COLORS["gold"], alpha=0.72)
        polish_axes(axes[1], "Prediction Interval Width", "Forecast horizon", "Uncertainty width")
        fig.tight_layout()
        return self._save(fig, output_path / "ensemble_forecast")

    def _series_axis_label(self) -> str:
        target = str(self.task.get("target_column", "target")).lower()
        if "case" in target or "incidence" in target:
            if self._is_cumulative_target():
                return "Cumulative cases"
            return "Incident cases"
        return str(self.task.get("target_column", "target")).replace("_", " ")

    def _plot_fallback(
        self,
        output_path: Path,
        series: dict[str, Any],
        test_series: dict[str, Any] | None,
        individual: dict[str, np.ndarray],
        ensemble: np.ndarray,
        intervals: dict[str, np.ndarray],
        backtest: dict[str, float],
        horizon_test_metrics: dict[str, dict[str, dict[str, float]]],
        rolling_origin_metrics: dict[str, dict[str, dict[str, float]]],
    ) -> list[str]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "figure.dpi": 160,
                "savefig.dpi": 300,
                "font.size": 10,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.alpha": 0.24,
                "axes.titleweight": "bold",
            }
        )
        observed = series["values"]
        observed_x = np.arange(observed.size)
        forecast_x = np.arange(observed.size, observed.size + ensemble.size)
        test_values = test_series["values"] if test_series else np.array([], dtype=float)
        test_x = np.arange(observed.size, observed.size + test_values.size)
        title = str(self.task.get("task_name", "public_health_forecast"))
        target = str(self.task.get("target_column", "target"))
        paths: list[str] = []

        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        ax.plot(observed_x, observed, color="#1f4e79", linewidth=2.2, label="Observed")
        if test_values.size:
            ax.plot(test_x, test_values, color="#222222", linewidth=1.9, linestyle=":", label="Held-out actual")
        palette = ["#d8a33f", "#7cad7c", "#8064a2", "#c77f7f", "#7b9acc"]
        for idx, (name, forecast) in enumerate(individual.items()):
            ax.plot(forecast_x, forecast, linewidth=1.25, linestyle="--", alpha=0.72, color=palette[idx % len(palette)], label=name)
        ax.plot(forecast_x, ensemble, color="#b13f2a", linewidth=2.5, label="Ensemble")
        ax.set_title(f"{title}: EbloaSci forecast comparison")
        ax.set_xlabel("Time step")
        ax.set_ylabel(target)
        ax.legend(frameon=False, ncol=2)
        paths.append(self._save(fig, output_path / "forecast_comparison"))

        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        ax.plot(observed_x, observed, color="#1f4e79", linewidth=2.2, label="Observed")
        if test_values.size:
            ax.plot(test_x, test_values, color="#222222", linewidth=1.9, linestyle=":", label="Held-out actual")
        ax.plot(forecast_x, ensemble, color="#b13f2a", linewidth=2.5, label="Ensemble forecast")
        ax.fill_between(forecast_x, intervals["q10"], intervals["q90"], color="#b13f2a", alpha=0.18, label="Model/innovation interval")
        ax.set_title(f"{title}: ensemble forecast")
        ax.set_xlabel("Time step")
        ax.set_ylabel(target)
        ax.legend(frameon=False)
        paths.append(self._save(fig, output_path / "ensemble_forecast"))

        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        model_matrix = np.vstack(list(individual.values())) if individual else ensemble.reshape(1, -1)
        per_step_distributions = [model_matrix[:, idx] for idx in range(ensemble.size)]
        ax.boxplot(per_step_distributions, positions=np.arange(1, ensemble.size + 1), widths=0.55, showfliers=False)
        ax.plot(np.arange(1, ensemble.size + 1), ensemble, color="#b13f2a", linewidth=2.0, label="Ensemble")
        ax.set_title(f"{title}: forecast distribution across models")
        ax.set_xlabel("Forecast step")
        ax.set_ylabel(target)
        ax.legend(frameon=False)
        paths.append(self._save(fig, output_path / "forecast_distribution"))

        if backtest:
            fig, ax = plt.subplots(figsize=(8.2, 4.8))
            model_names = list(backtest.keys())
            scores = [backtest[name] for name in model_names]
            bars = ax.bar(model_names, scores, color=["#0f4c81", "#c0392b", "#2e7d32", "#b8860b", "#6f5aa7"][: len(model_names)], alpha=0.82)
            ax.set_title(f"{title}: model performance comparison")
            ax.set_xlabel("Model")
            ax.set_ylabel("Validation MAE")
            ax.tick_params(axis="x", rotation=20)
            for bar, score in zip(bars, scores):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{score:.3f}", ha="center", va="bottom", fontsize=8)
            paths.append(self._save(fig, output_path / "validation_model_performance"))

            fig, ax = plt.subplots(figsize=(8.2, 4.6))
            ordered_scores = sorted(backtest.items(), key=lambda kv: kv[1])
            ax.plot(range(1, len(ordered_scores) + 1), [score for _, score in ordered_scores], marker="o", color="#0f4c81", linewidth=2.0)
            ax.set_xticks(range(1, len(ordered_scores) + 1))
            ax.set_xticklabels([name for name, _ in ordered_scores], rotation=20)
            ax.set_title(f"{title}: ordered validation scores")
            ax.set_xlabel("Model rank")
            ax.set_ylabel("Validation MAE")
            paths.append(self._save(fig, output_path / "validation_cv_scores"))
        horizon_plot = self._plot_horizon_error_profile(output_path, individual, backtest, horizon_test_metrics, rolling_origin_metrics)
        if horizon_plot:
            paths.append(horizon_plot)
        return paths

    def _plot_horizon_error_profile(
        self,
        output_path: Path,
        individual: dict[str, np.ndarray],
        backtest: dict[str, float],
        horizon_test_metrics: dict[str, dict[str, dict[str, float]]],
        rolling_origin_metrics: dict[str, dict[str, dict[str, float]]],
    ) -> str:
        source = horizon_test_metrics or rolling_origin_metrics
        if not source:
            return ""

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes = self._load_ebloasci_plot_helpers()
        if apply_sci_style is not None:
            apply_sci_style()

        display_models = self._select_display_models(individual, backtest, max_models=3)
        ordered_models = [name for name in display_models if name in source]
        if "ensemble" in source:
            ordered_models.append("ensemble")
        ordered_models = list(dict.fromkeys(ordered_models))
        if not ordered_models:
            ordered_models = [name for name in source.keys() if name == "ensemble"][:1]
        if not ordered_models:
            return ""

        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        for idx, model_name in enumerate(ordered_models):
            horizon_map = source.get(model_name, {})
            horizon_points = sorted(int(key[1:]) for key in horizon_map.keys() if key.startswith("h"))
            if not horizon_points:
                continue
            maes = [float(horizon_map[f"h{h}"].get("mae", np.nan)) for h in horizon_points]
            color = SCI_COLORS["secondary"] if model_name == "ensemble" else MODEL_PALETTE[idx % len(MODEL_PALETTE)]
            linewidth = 2.8 if model_name == "ensemble" else 1.8
            marker = "o" if model_name == "ensemble" else "s"
            ax.plot(horizon_points, maes, marker=marker, linewidth=linewidth, color=color, label=model_name)

        title = "Horizon Error Profile"
        subtitle_suffix = "held-out test" if horizon_test_metrics else "rolling-origin"
        polish_axes(ax, f"{title} ({subtitle_suffix})", "Forecast horizon", "MAE")
        ax.legend(frameon=False, ncol=2, loc="upper left")
        return self._save(fig, output_path / "horizon_error_profile")

    def _load_ebloasci_plot_helpers(self):
        ebloasci_path = Path(__file__).resolve().parents[2] / "ebloasci_core"
        if str(ebloasci_path) not in sys.path:
            sys.path.append(str(ebloasci_path))
        try:
            from utils.plot_style import apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes

            return apply_sci_style, MODEL_PALETTE, SCI_COLORS, polish_axes
        except Exception:
            return None, ["#0f4c81", "#c0392b", "#2e7d32", "#b8860b"], {"ink": "#1f2933", "secondary": "#c0392b", "accent": "#2e7d32", "muted": "#6c757d"}, lambda ax, title=None, xlabel=None, ylabel=None: (
                ax.set_title(title) if title else None,
                ax.set_xlabel(xlabel) if xlabel is not None else None,
                ax.set_ylabel(ylabel) if ylabel is not None else None,
            )

    def _truncate_series(self, payload: dict[str, Any], length: int) -> dict[str, Any]:
        return {
            "values": np.array(payload.get("values", []), dtype=float)[:length],
            "dates": list(payload.get("dates", []))[:length],
            "rows": list(payload.get("rows", []))[:length],
        }

    def _exogenous_forecasts(self, series_payload: dict[str, Any], horizon: int) -> dict[str, np.ndarray]:
        values = np.array(series_payload.get("values", []), dtype=float)
        rows = series_payload.get("rows") or []
        if values.size < 5 or not rows:
            return {}
        exog_columns = self._exogenous_columns(rows)
        if not exog_columns:
            return {}
        exog_matrix = self._build_exogenous_matrix(rows, exog_columns)
        if exog_matrix is None or exog_matrix.shape[0] != values.size:
            return {}
        if exog_matrix.shape[0] < 5:
            return {}

        forecasts: dict[str, np.ndarray] = {}
        linear = self._recursive_exogenous_regression(values, exog_matrix, horizon, model_type="linear")
        if linear is not None:
            forecasts["ExogenousLinear"] = linear
        ridge = self._recursive_exogenous_regression(values, exog_matrix, horizon, model_type="ridge")
        if ridge is not None:
            forecasts["ExogenousRidge"] = ridge
        return forecasts

    def _exogenous_columns(self, rows: list[dict[str, Any]]) -> list[str]:
        configured = self.task.get("exogenous_columns")
        if isinstance(configured, list) and configured:
            return [str(item) for item in configured]

        excluded = {
            str(self.task.get("target_column", "")),
            str(self.task.get("date_column", "")),
            "source_note",
            "location",
        }
        candidate_columns: list[str] = []
        sample = rows[0] if rows else {}
        priority = [
            "active_cases",
            "cumulative_cases",
            "deaths",
            "intervention_index",
            "mobility_index",
            "flight_volume",
            "behavior_response_index",
            "population_total",
            "is_imputed",
            "intervention_imputed",
            "mobility_imputed",
            "behavior_imputed",
            "day_index",
        ]
        for column in priority:
            if column in sample and column not in excluded:
                candidate_columns.append(column)
        for column in sample.keys():
            if column in excluded or column in candidate_columns:
                continue
            if self._column_numeric(rows, column):
                candidate_columns.append(column)
        return candidate_columns[:8]

    def _column_numeric(self, rows: list[dict[str, Any]], column: str) -> bool:
        seen = 0
        numeric = 0
        for row in rows:
            raw = row.get(column)
            if raw in {None, ""}:
                continue
            seen += 1
            try:
                float(raw)
                numeric += 1
            except Exception:
                return False
        return seen > 0 and numeric == seen

    def _build_exogenous_matrix(self, rows: list[dict[str, Any]], columns: list[str]) -> np.ndarray | None:
        matrix: list[list[float]] = []
        for row in rows:
            row_values: list[float] = []
            for column in columns:
                raw = row.get(column, 0.0)
                try:
                    row_values.append(float(raw))
                except Exception:
                    row_values.append(0.0)
            matrix.append(row_values)
        if not matrix:
            return None
        return np.array(matrix, dtype=float)

    def _recursive_exogenous_regression(
        self,
        values: np.ndarray,
        exog_matrix: np.ndarray,
        horizon: int,
        model_type: str,
    ) -> np.ndarray | None:
        if values.size < 5 or exog_matrix.shape[0] != values.size:
            return None
        try:
            from sklearn.linear_model import LinearRegression, Ridge

            ModelClass = LinearRegression if model_type == "linear" else Ridge
            model = ModelClass() if model_type == "linear" else ModelClass(alpha=1.0)
            lag_y = np.array(values[:-1], dtype=float)
            y_train = np.array(values[1:], dtype=float)
            if self._use_log_target():
                lag_y = np.log1p(np.maximum(0.0, lag_y))
                y_train = np.log1p(np.maximum(0.0, y_train))
            x_train = np.column_stack([lag_y, exog_matrix[1:]])
            model.fit(x_train, y_train)
            last_y = float(values[-1])
            future_exog = exog_matrix[-1]
            preds: list[float] = []
            for _ in range(horizon):
                lag_feature = np.log1p(max(0.0, last_y)) if self._use_log_target() else last_y
                features = np.concatenate([[lag_feature], future_exog]).reshape(1, -1)
                next_y = float(model.predict(features)[0])
                if self._use_log_target():
                    next_y = float(np.expm1(next_y))
                preds.append(next_y)
                last_y = next_y
            return np.array(preds, dtype=float)
        except Exception as exc:
            logger.debug(f"{model_type} exogenous regression unavailable: {exc}")
            return None

    def _series_to_dataframe(self, payload: dict[str, Any] | None):
        import pandas as pd

        payload = payload or {"dates": [], "values": []}
        values = np.array(payload.get("values", []), dtype=float)
        dates = payload.get("dates", [])
        if dates:
            index = pd.to_datetime(pd.Series(dates), errors="coerce")
            if index.notna().sum() == len(index):
                return pd.DataFrame({"value": values}, index=pd.DatetimeIndex(index))
        return pd.DataFrame({"value": values}, index=pd.RangeIndex(start=0, stop=len(values)))

    def _synthetic_test_dataframe(self, series: dict[str, Any], horizon: int):
        import pandas as pd

        history = self._series_to_dataframe(series)
        base_value = float(history["value"].iloc[-1]) if not history.empty else 0.0
        if isinstance(history.index, pd.DatetimeIndex) and len(history.index) >= 2:
            delta = history.index[-1] - history.index[-2]
            if delta <= pd.Timedelta(0):
                delta = pd.Timedelta(days=1)
            index = pd.date_range(start=history.index[-1] + delta, periods=horizon, freq=delta)
        else:
            index = pd.RangeIndex(start=len(history), stop=len(history) + horizon)
        return pd.DataFrame({"value": np.full(horizon, base_value, dtype=float)}, index=index)

    def _ebloasci_confidence_payload(self, ensemble: np.ndarray, intervals: dict[str, np.ndarray]) -> dict[str, Any]:
        center = np.array(ensemble, dtype=float)
        q10 = np.array(intervals["q10"], dtype=float)
        q90 = np.array(intervals["q90"], dtype=float)
        half_width = np.maximum(q90 - center, center - q10)
        return {
            "80%": {"lower": np.maximum(0.0, center - half_width * 0.7).tolist(), "upper": (center + half_width * 0.7).tolist()},
            "90%": {"lower": np.maximum(0.0, center - half_width * 0.9).tolist(), "upper": (center + half_width * 0.9).tolist()},
            "95%": {"lower": np.maximum(0.0, center - half_width * 1.1).tolist(), "upper": (center + half_width * 1.1).tolist()},
        }

    def _save(self, fig: Any, path_without_suffix: Path) -> str:
        fig.tight_layout()
        png_path = path_without_suffix.with_suffix(".png")
        pdf_path = path_without_suffix.with_suffix(".pdf")
        fig.savefig(png_path, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        try:
            import matplotlib.pyplot as plt

            plt.close(fig)
        except Exception:
            fig.clear()
        return str(png_path)

    def _future_dates(self, observed_dates: list[str], horizon: int) -> list[str]:
        parsed = [self._parse_date(value) for value in observed_dates if value]
        parsed = [value for value in parsed if value is not None]
        if not parsed:
            return ["" for _ in range(horizon)]
        delta = parsed[-1] - parsed[-2] if len(parsed) >= 2 else timedelta(days=1)
        if delta.days <= 0:
            delta = timedelta(days=1)
        return [(parsed[-1] + delta * idx).date().isoformat() for idx in range(1, horizon + 1)]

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

    def _is_cumulative_target(self) -> bool:
        name = str(self.task.get("target_column", "")).lower()
        return "cumul" in name or "total" in name

    def _use_log_target(self) -> bool:
        return bool(self.task.get("non_negative_target", True)) and not self._is_cumulative_target()

    def _postprocess(self, values: np.ndarray, cumulative_mode: bool | None = None) -> np.ndarray:
        values = np.maximum(0.0, np.array(values, dtype=float))
        if cumulative_mode is None:
            cumulative_mode = self._is_cumulative_target()
        if cumulative_mode:
            values = np.maximum.accumulate(values)
        return values
