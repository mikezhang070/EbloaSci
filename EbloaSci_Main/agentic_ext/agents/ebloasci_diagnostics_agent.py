from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import write_json


class EbloaSciDiagnosticsAgent:
    """Generate EbloaSci preprocessing and descriptive analysis outputs for ebola virus disease data."""

    def __init__(self, task_config: str):
        self.task = task_from_config(task_config)

    def run(
        self,
        output_dir: str,
        data_override: pd.DataFrame | None = None,
        slice_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        df = self._coerce_dataframe(data_override) if data_override is not None else self._load_dataframe()
        if df.empty:
            report = {"status": "empty", "visualizations": [], "analysis_report_path": ""}
            write_json(output_path / "ebloasci_analysis_report.json", report)
            return report

        try:
            visualizations = self._generate_visualizations(df, output_path)
        except ModuleNotFoundError as exc:
            visualizations = []
            write_json(
                output_path / "ebloasci_diagnostics_warning.json",
                {
                    "warning": f"Diagnostic visualizations skipped because plotting dependency is unavailable: {exc}",
                    "status": "visualizations_skipped",
                },
            )
        analysis = self._generate_analysis_report(df, visualizations, slice_metadata=slice_metadata)
        analysis_path = output_path / "ebloasci_analysis_report.json"
        write_json(analysis_path, analysis)
        return {
            "status": "ok",
            "rows": int(len(df)),
            "visualizations": visualizations,
            "analysis_report_path": str(analysis_path),
        }

    def _curated_public_health_mode(self) -> bool:
        return str(self.task.get("task_domain", "")).lower() == "public_health"

    def _coerce_dataframe(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        if "value" not in out.columns:
            first_numeric = out.select_dtypes(include=[np.number]).columns.tolist()
            if not first_numeric:
                return pd.DataFrame(columns=["value"])
            out = out.rename(columns={first_numeric[0]: "value"})
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        out = out.dropna(subset=["value"])
        if not isinstance(out.index, pd.DatetimeIndex):
            out.index = pd.RangeIndex(start=0, stop=len(out))
        return out.sort_index()

    def _load_dataframe(self) -> pd.DataFrame:
        data_path = Path(str(self.task.get("data_path", "")))
        target_column = str(self.task.get("target_column", "value"))
        date_column = str(self.task.get("date_column", "date"))
        if not data_path.exists():
            return pd.DataFrame(columns=["value"])

        df = pd.read_csv(data_path, encoding="utf-8-sig")
        if target_column not in df.columns:
            return pd.DataFrame(columns=["value"])

        out = pd.DataFrame({"value": pd.to_numeric(df[target_column], errors="coerce")}).dropna()
        if date_column in df.columns:
            parsed = pd.to_datetime(df.loc[out.index, date_column], errors="coerce")
            if parsed.notna().sum() >= max(2, len(out) // 2):
                out.index = parsed.ffill()
        if not isinstance(out.index, pd.DatetimeIndex):
            out.index = pd.RangeIndex(start=0, stop=len(out))
        return out.sort_index()

    def _load_plot_helpers(self):
        ebloasci_path = Path(__file__).resolve().parents[2] / "ebloasci_core"
        if str(ebloasci_path) not in sys.path:
            sys.path.append(str(ebloasci_path))
        from utils.plot_style import SCI_COLORS, add_panel_label, apply_sci_style, format_time_axis, polish_axes, save_figure

        return SCI_COLORS, add_panel_label, apply_sci_style, format_time_axis, polish_axes, save_figure

    def _generate_visualizations(self, data: pd.DataFrame, output_path: Path) -> list[str]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        from scipy import stats
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

        SCI_COLORS, add_panel_label, apply_sci_style, format_time_axis, polish_axes, save_figure = self._load_plot_helpers()
        apply_sci_style()
        visualizations: list[str] = []
        curated_public_health = self._curated_public_health_mode()

        series = data["value"].dropna()
        growth = series.diff().fillna(0.0)

        # preprocess_time_series
        if curated_public_health:
            fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
            axes[0].plot(data.index, series, label="Observed", color=SCI_COLORS["primary"], linewidth=2.2)
            axes[0].plot(data.index, series.rolling(max(2, min(3, len(series)))).mean(), label="Short-term mean", color=SCI_COLORS["accent"], linewidth=1.7, alpha=0.9)
            polish_axes(axes[0], "Observed Surveillance Signal", "Time", "Target")
            axes[0].legend(loc="upper left")
            bar_kwargs = {"width": 0.8} if not isinstance(data.index, pd.DatetimeIndex) else {}
            axes[1].bar(data.index, growth, color=np.where(growth >= 0, SCI_COLORS["secondary"], SCI_COLORS["teal"]), alpha=0.75, **bar_kwargs)
            axes[1].axhline(0.0, color=SCI_COLORS["muted"], linewidth=1.0)
            polish_axes(axes[1], "Step-to-Step Change", "Time", "Delta")
            if isinstance(data.index, pd.DatetimeIndex):
                format_time_axis(axes[1])
            add_panel_label(axes[0], "A")
            add_panel_label(axes[1], "B")
            visualizations.append(save_figure(fig, output_path / "preprocess_time_series.png"))
            plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            ax.plot(data.index, data["value"], label="value", color=SCI_COLORS["primary"])
            polish_axes(ax, "Cleaned Time Series", "Time", "Value")
            if isinstance(data.index, pd.DatetimeIndex):
                format_time_axis(ax)
            ax.legend(loc="upper left")
            visualizations.append(save_figure(fig, output_path / "preprocess_time_series.png"))
            plt.close(fig)

        if not curated_public_health:
            # preprocess_distribution
            fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.4))
            axes[0, 0].plot(data.index, data["value"], color=SCI_COLORS["primary"])
            polish_axes(axes[0, 0], "Time Series", "Time", "Value")
            if isinstance(data.index, pd.DatetimeIndex):
                format_time_axis(axes[0, 0])
            sns.histplot(series, kde=True, ax=axes[0, 1], bins=min(30, max(8, len(series) // 3)), color=SCI_COLORS["primary"])
            polish_axes(axes[0, 1], "Histogram and KDE", "Value", "Frequency")
            axes[1, 0].boxplot(series, patch_artist=True, boxprops={"facecolor": "#d7e6f5"})
            polish_axes(axes[1, 0], "Box Plot", "", "Value")
            stats.probplot(series, dist="norm", plot=axes[1, 1])
            polish_axes(axes[1, 1], "Q-Q Plot", axes[1, 1].get_xlabel(), axes[1, 1].get_ylabel())
            for label, ax in zip(["A", "B", "C", "D"], axes.flatten()):
                add_panel_label(ax, label)
            visualizations.append(save_figure(fig, output_path / "preprocess_distribution.png"))
            plt.close(fig)
        else:
            fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8))
            sns.histplot(series, kde=True, ax=axes[0], bins=min(10, max(4, len(series) // 2 + 1)), color=SCI_COLORS["primary"])
            polish_axes(axes[0], "Value Distribution", "Target", "Count")
            axes[1].boxplot(series, patch_artist=True, boxprops={"facecolor": "#d7e6f5"})
            polish_axes(axes[1], "Range And Outliers", "", "Target")
            ordered = np.sort(series.to_numpy(dtype=float))
            axes[2].plot(np.arange(1, len(ordered) + 1), ordered, marker="o", color=SCI_COLORS["secondary"], linewidth=1.8, markersize=4)
            polish_axes(axes[2], "Ordered Observations", "Rank", "Target")
            for label, ax in zip(["A", "B", "C"], axes.flatten()):
                add_panel_label(ax, label)
            visualizations.append(save_figure(fig, output_path / "preprocess_distribution.png"))
            plt.close(fig)

        # preprocess_rolling_stats
        window_size = max(2, min(int(os.getenv("EBLOASCI_ROLLING_WINDOW", "24")), max(2, len(series) // 3)))
        if curated_public_health:
            fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.8), sharex=True)
            rolling_mean = data["value"].rolling(window_size).mean()
            rolling_std = data["value"].rolling(window_size).std()
            axes[0].plot(data.index, data["value"], color=SCI_COLORS["light"], linewidth=4.0, alpha=0.9, label="Observed")
            axes[0].plot(data.index, rolling_mean, label="Rolling mean", color=SCI_COLORS["primary"], linewidth=2.1)
            polish_axes(axes[0], f"Local Level (window={window_size})", "Time", "Target")
            axes[0].legend(loc="upper left")
            axes[1].plot(data.index, rolling_std, label="Rolling std", color=SCI_COLORS["secondary"], linewidth=2.0)
            axes[1].fill_between(np.arange(len(rolling_std)) if not isinstance(data.index, pd.DatetimeIndex) else data.index, 0, rolling_std.fillna(0.0), color=SCI_COLORS["secondary"], alpha=0.14)
            polish_axes(axes[1], "Local Volatility", "Time", "Rolling std")
            if isinstance(data.index, pd.DatetimeIndex):
                format_time_axis(axes[1])
            add_panel_label(axes[0], "A")
            add_panel_label(axes[1], "B")
            visualizations.append(save_figure(fig, output_path / "preprocess_rolling_stats.png"))
            plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            ax.plot(data.index, data["value"].rolling(window_size).mean(), label="rolling mean", color=SCI_COLORS["primary"])
            ax.plot(data.index, data["value"].rolling(window_size).std(), label="rolling std", color=SCI_COLORS["secondary"], alpha=0.85)
            polish_axes(ax, f"Rolling Statistics (window={window_size})", "Time", "Value")
            if isinstance(data.index, pd.DatetimeIndex):
                format_time_axis(ax)
            ax.legend(loc="upper left")
            visualizations.append(save_figure(fig, output_path / "preprocess_rolling_stats.png"))
            plt.close(fig)

        # preprocess_autocorrelation
        if not curated_public_health and len(series) >= 6:
            max_lags = min(20, max(2, len(series) // 2 - 1))
            fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.2))
            plot_acf(series, ax=axes[0], lags=max_lags, title="Autocorrelation Function")
            plot_pacf(series, ax=axes[1], lags=max_lags, title="Partial Autocorrelation Function")
            for ax in axes:
                polish_axes(ax, ax.get_title(), "Lag", "Correlation")
            add_panel_label(axes[0], "A")
            add_panel_label(axes[1], "B")
            visualizations.append(save_figure(fig, output_path / "preprocess_autocorrelation.png"))
            plt.close(fig)

        # preprocess_seasonal_decomposition
        if not curated_public_health and len(series) >= 12:
            try:
                from statsmodels.tsa.seasonal import seasonal_decompose

                period = max(2, min(int(os.getenv("EBLOASCI_SEASONAL_PERIOD", "7")), len(series) // 3))
                decomposition = seasonal_decompose(series, period=period, extrapolate_trend="freq")
                fig, axes = plt.subplots(4, 1, figsize=(8.5, 7.5), sharex=True)
                decomposition.observed.plot(ax=axes[0], color=SCI_COLORS["primary"])
                decomposition.trend.plot(ax=axes[1], color=SCI_COLORS["secondary"])
                decomposition.seasonal.plot(ax=axes[2], color=SCI_COLORS["accent"])
                decomposition.resid.plot(ax=axes[3], color=SCI_COLORS["muted"])
                for ax, label in zip(axes, ["Observed", "Trend", "Seasonal", "Residual"]):
                    polish_axes(ax, label, "", "Value")
                if isinstance(data.index, pd.DatetimeIndex):
                    format_time_axis(axes[-1])
                visualizations.append(save_figure(fig, output_path / "preprocess_seasonal_decomposition.png"))
                plt.close(fig)
            except Exception:
                pass

        # preprocess_lag_scatter
        if not curated_public_health and len(series) >= 3:
            fig, ax = plt.subplots(figsize=(5.8, 5.2))
            ax.scatter(series.shift(1).dropna(), series.iloc[1:], s=18, alpha=0.65, color=SCI_COLORS["primary"], edgecolors="none")
            polish_axes(ax, "Lag-1 Relationship", "Value(t-1)", "Value(t)")
            visualizations.append(save_figure(fig, output_path / "preprocess_lag_scatter.png"))
            plt.close(fig)

        return visualizations

    def _generate_analysis_report(
        self,
        data: pd.DataFrame,
        visualizations: list[str],
        slice_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        series = data["value"].dropna()
        slope = float(np.polyfit(range(len(series)), series.values, 1)[0]) if len(series) > 1 else 0.0
        lag1 = float(series.autocorr(lag=1)) if len(series) > 2 else float("nan")
        return {
            "task_name": self.task.get("task_name"),
            "target_column": self.task.get("target_column"),
            "dataset_description": self.task.get("dataset_description"),
            "slice_metadata": slice_metadata or {},
            "basic_stats": {
                "count": int(len(series)),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
                "linear_slope": slope,
                "lag1_autocorrelation": lag1 if np.isfinite(lag1) else None,
            },
            "interpretation": {
                "trend": "upward drift" if slope > 0.01 else "downward drift" if slope < -0.01 else "roughly stable",
                "persistence": "high" if np.isfinite(lag1) and lag1 > 0.7 else "moderate" if np.isfinite(lag1) and lag1 > 0.3 else "low",
                "visualization_count": len(visualizations),
            },
            "visualizations": visualizations,
        }
