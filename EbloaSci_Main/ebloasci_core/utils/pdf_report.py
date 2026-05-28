"""Build a PDF report that pairs generated figures with interpretation text."""

from __future__ import annotations

import json
import logging
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np

from utils.plot_style import SCI_COLORS, apply_sci_style
from utils.llm_utils import create_chat_llm

logging.getLogger("fontTools").setLevel(logging.ERROR)
logging.getLogger("fontTools.subset").setLevel(logging.ERROR)


def _append_extra_site_packages() -> None:
    extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", "").strip()
    if not extra_paths:
        return
    for raw_path in extra_paths.split(os.pathsep):
        candidate = raw_path.strip()
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.append(candidate)


FIGURE_ORDER = [
    "preprocess_time_series",
    "preprocess_distribution",
    "preprocess_rolling_stats",
    "preprocess_autocorrelation",
    "preprocess_seasonal_decomposition",
    "preprocess_lag_scatter",
    "forecast_comparison",
    "ensemble_forecast",
    "forecast_distribution",
]

PUBLIC_HEALTH_FIGURE_ORDER = [
    "aggregate_model_performance",
    "aggregate_horizon_profile",
    "aggregate_slice_performance",
    "aggregate_risk_overview",
    "preprocess_time_series",
    "preprocess_distribution",
    "preprocess_rolling_stats",
    "validation_model_performance",
    "horizon_error_profile",
    "forecast_comparison",
    "ensemble_forecast",
    "daily_and_cumulative_forecast",
    "forecast_risk_trajectory",
    "surveillance_overview",
    "cases_vs_intervention_index",
    "cases_vs_mobility_index",
    "cases_vs_behavior_response_index",
    "cases_vs_reporting_intensity_index",
]

PUBLIC_HEALTH_SLICE_FIGURE_ORDER = [
    "preprocess_time_series",
    "preprocess_distribution",
    "preprocess_rolling_stats",
    "validation_model_performance",
    "horizon_error_profile",
    "forecast_comparison",
    "ensemble_forecast",
    "daily_and_cumulative_forecast",
    "forecast_risk_trajectory",
    "surveillance_overview",
    "cases_vs_intervention_index",
    "cases_vs_mobility_index",
    "cases_vs_behavior_response_index",
    "cases_vs_reporting_intensity_index",
]


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _wrap(text: str, width: int = 58) -> str:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    return "\n\n".join(textwrap.fill(p, width=width) for p in paragraphs)


def _plain_text_from_markdown(markdown: str) -> str:
    lines = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        stripped = stripped.lstrip("#").strip()
        stripped = stripped.replace("**", "").replace("__", "")
        lines.append(stripped)
    return "\n".join(lines).strip()


def _figure_rank(path: Path) -> tuple[int, str]:
    stem = path.stem
    for idx, key in enumerate(FIGURE_ORDER):
        if stem == key or stem.startswith(key):
            return idx, stem
    return len(FIGURE_ORDER), stem


def _matches_figure_group(stem: str, ordered_keys: list[str]) -> bool:
    return any(stem == key or stem.startswith(key) for key in ordered_keys)


def _ordered_pngs(paths: list[Path], ordered_keys: list[str]) -> list[Path]:
    filtered = [path for path in paths if _matches_figure_group(path.stem, ordered_keys)]
    return sorted(
        filtered,
        key=lambda p: (
            next((idx for idx, key in enumerate(ordered_keys) if p.stem == key or p.stem.startswith(key)), len(ordered_keys)),
            p.stem,
        ),
    )


def _metric_summary(slice_dir: Path) -> str:
    report = _load_json(slice_dir / "forecast_report.json")
    metrics = report.get("test_metrics") or {}
    if not metrics:
        return ""
    parts = []
    for model_name, values in metrics.items():
        try:
            mae = float(values.get("mae", np.nan))
            mape = float(values.get("mape", np.nan))
            if np.isfinite(mae) and np.isfinite(mape):
                parts.append(f"{model_name}: MAE={mae:.3f}, MAPE={mape:.2f}%")
        except Exception:
            continue
    return "; ".join(parts[:5])


def _caption_for(path: Path, config: dict[str, Any], slice_dir: Path) -> str:
    stem = path.stem
    dataset_context = os.getenv(
        "EBLOASCI_DATASET_DESCRIPTION",
        config.get(
            "dataset_description",
            "EbloaSci ebola virus disease surveillance series; target column represents incident cases.",
        ),
    )
    target = config.get("value_column", "value")
    horizon = config.get("horizon", "unknown")
    metrics = _metric_summary(slice_dir)

    if "preprocess_time_series" in stem:
        body = (
            f"This panel shows the cleaned {target} sequence for the current slice. "
            f"Under the dataset context ({dataset_context}), sustained rises or drops indicate changes in the operating "
            "state of the system rather than isolated noise. The visual trend and local fluctuations are the first evidence "
            "used to judge whether simple baselines are sufficient or whether models need stronger temporal structure."
        )
    elif "preprocess_distribution" in stem:
        body = (
            f"The distribution diagnostics summarize the empirical range, central tendency, tails, and normality of {target}. "
            "A narrow distribution suggests stable operation; heavy tails or asymmetric behavior imply rare high-load or "
            "low-load episodes that can dominate forecasting error and uncertainty intervals."
        )
    elif "preprocess_rolling_stats" in stem:
        body = (
            "The rolling mean and rolling standard deviation show how the local level and volatility evolve through time. "
            "A drifting rolling mean indicates non-stationarity, while bursts in rolling variability suggest periods where "
            "forecast uncertainty should widen."
        )
    elif "preprocess_autocorrelation" in stem:
        body = (
            "ACF and PACF quantify serial dependence. Strong low-lag correlation means recent observations carry useful "
            "predictive information, supporting autoregressive and exponential-smoothing baselines. Slow decay suggests "
            "persistent memory in the process."
        )
    elif "preprocess_seasonal_decomposition" in stem:
        body = (
            "The decomposition separates observed values into trend, seasonal, and residual components. Clear seasonality "
            "means the forecasting model should preserve periodic behavior; large residual swings highlight events or "
            "irregular changes not explained by trend-seasonal structure alone."
        )
    elif "preprocess_lag_scatter" in stem:
        body = (
            "The lag-1 scatter plot checks one-step persistence. Points concentrated around an increasing diagonal indicate "
            "that current values strongly depend on the previous step, which is useful for short-horizon prediction."
        )
    elif "forecast_comparison" in stem:
        body = (
            f"This comparison overlays individual model forecasts against the observed test window for a {horizon}-step horizon. "
            "Divergence between model curves reveals model uncertainty; agreement between baselines suggests a stable signal "
            "that can be captured without over-complex modeling."
        )
    elif "ensemble_forecast" in stem:
        body = (
            f"The ensemble forecast combines the selected baselines and displays prediction intervals. {metrics} "
            "If the observed test curve stays inside the interval, uncertainty calibration is reasonable; systematic departures "
            "indicate missed regime shifts or inadequate model diversity."
        )
    elif "forecast_distribution" in stem:
        body = (
            "The forecast distribution panels show cross-model spread at selected horizons. Wider spread at later steps is "
            "expected in time series forecasting and should be interpreted as increasing epistemic uncertainty across baseline choices."
        )
    else:
        body = (
            f"This figure supports interpretation of {target} dynamics under the dataset context: {dataset_context}. "
            "It should be read together with model metrics and adjacent diagnostic plots."
        )

    return body


def build_visual_pdf_report(
    output_dir: str | Path,
    report_path: str | Path,
    config: dict[str, Any],
    run_summary: dict[str, Any] | None = None,
    narrative_markdown: str | None = None,
) -> str:
    """Create a multi-page PDF from all generated PNG figures."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    apply_sci_style()
    output_path = Path(output_dir)
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if run_summary and str(run_summary.get("task", {}).get("task_domain", "")).lower() == "public_health":
        png_files = sorted(
            _ordered_pngs(list(output_path.glob("slice_*/*.png")), PUBLIC_HEALTH_SLICE_FIGURE_ORDER),
            key=lambda p: (p.parent.name, next((idx for idx, key in enumerate(PUBLIC_HEALTH_SLICE_FIGURE_ORDER) if p.stem == key or p.stem.startswith(key)), len(PUBLIC_HEALTH_SLICE_FIGURE_ORDER))),
        )
    else:
        png_files = sorted(output_path.glob("slice_*/*.png"), key=lambda p: (p.parent.name, _figure_rank(p)))
    if not png_files:
        return ""

    dataset_context = os.getenv(
        "EBLOASCI_DATASET_DESCRIPTION",
        config.get(
            "dataset_description",
            "EbloaSci ebola virus disease surveillance series; target column represents incident cases.",
        ),
    )

    with PdfPages(target) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.patch.set_facecolor("white")
        fig.text(0.06, 0.86, "EbloaSci Visual Analysis Report", fontsize=20, fontweight="bold", color=SCI_COLORS["ink"])
        fig.text(0.06, 0.78, _wrap(f"Dataset context: {dataset_context}", 95), fontsize=10.5, color=SCI_COLORS["ink"])
        fig.text(
            0.06,
            0.68,
            _wrap(
                "This report consolidates preprocessing diagnostics and forecasting visualizations. "
                "Each figure is paired with an interpretation focused on temporal behavior, uncertainty, and forecasting implications.",
                95,
            ),
            fontsize=10.5,
            color=SCI_COLORS["ink"],
        )
        if narrative_markdown:
            narrative_text = _plain_text_from_markdown(narrative_markdown)
            fig.text(0.06, 0.44, _wrap(narrative_text[:1200], 105), fontsize=9.3, color=SCI_COLORS["ink"])
        if run_summary and run_summary.get("aggregated_results"):
            agg = run_summary["aggregated_results"].get("test_metrics", {}).get("ensemble", {})
            if agg:
                mse = float(agg.get("mse", np.nan))
                mae = float(agg.get("mae", np.nan))
                mape = float(agg.get("mape", np.nan))
                summary = f"Final ensemble performance: MSE={mse:.4f}, MAE={mae:.4f}, MAPE={mape:.2f}%."
                fig.text(0.06, 0.55, _wrap(summary, 95), fontsize=11, color=SCI_COLORS["secondary"], fontweight="bold")
        fig.text(0.06, 0.14, f"Figures included: {len(png_files)}", fontsize=10, color=SCI_COLORS["muted"])
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for png_path in png_files:
            slice_dir = png_path.parent
            caption = _caption_for(png_path, config, slice_dir)
            image = plt.imread(png_path)

            fig = plt.figure(figsize=(11.7, 8.3))
            fig.patch.set_facecolor("white")
            ax_img = fig.add_axes([0.04, 0.12, 0.62, 0.78])
            ax_txt = fig.add_axes([0.70, 0.16, 0.26, 0.70])
            ax_img.imshow(image)
            ax_img.axis("off")
            ax_txt.axis("off")

            title = f"{slice_dir.name} | {png_path.stem.replace('_', ' ').title()}"
            fig.text(0.04, 0.94, title, fontsize=14, fontweight="bold", color=SCI_COLORS["ink"])
            ax_txt.text(
                0,
                1,
                _wrap(caption, 42),
                va="top",
                ha="left",
                fontsize=10,
                color=SCI_COLORS["ink"],
                linespacing=1.35,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    return str(target)


def _public_health_metric_summary(output_dir: Path) -> str:
    report = _load_json(output_dir / "calibration_report.json")
    if not report:
        return ""
    parts = []
    if report.get("forecast_method"):
        parts.append(f"method={report['forecast_method']}")
    if report.get("mean_point_forecast") is not None:
        parts.append(f"mean forecast={float(report['mean_point_forecast']):.3f}")
    if report.get("max_point_forecast") is not None:
        parts.append(f"max forecast={float(report['max_point_forecast']):.3f}")
    if report.get("high_risk_steps") is not None:
        parts.append(f"high-risk steps={int(report['high_risk_steps'])}")
    return "; ".join(parts)


def _forecast_table_summary(output_dir: Path) -> dict[str, Any]:
    summary = _load_json(output_dir / "forecast_table_summary.json")
    if summary:
        return summary
    csv_path = output_dir / "point_forecast.csv"
    if not csv_path.exists():
        return {}
    import csv

    rows = []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except Exception:
        return {}
    if not rows:
        return {}
    daily = []
    for row in rows:
        try:
            daily.append(float(row.get("point_forecast", 0.0)))
        except Exception:
            daily.append(0.0)
    daily_arr = np.array(daily, dtype=float)
    peak_idx = int(np.argmax(daily_arr)) if daily_arr.size else 0
    return {
        "forecast_days": len(rows),
        "total_forecast_cases": float(np.sum(daily_arr)),
        "ending_cumulative_forecast": float(rows[-1].get("cumulative_forecast", np.sum(daily_arr)) or 0.0),
        "peak_daily_forecast": float(daily_arr[peak_idx]) if daily_arr.size else 0.0,
        "peak_forecast_date": rows[peak_idx].get("date", "") if rows else "",
        "first_forecast_date": rows[0].get("date", "") if rows else "",
        "last_forecast_date": rows[-1].get("date", "") if rows else "",
    }


def _public_health_caption_for(path: Path, config: dict[str, Any], output_dir: Path) -> str:
    stem = path.stem
    dataset_context = os.getenv(
        "EBLOASCI_DATASET_DESCRIPTION",
        config.get("dataset_description", "Public-health infectious disease surveillance time series."),
    )
    target = config.get("target_column", "target")
    horizon = config.get("horizon", "unknown")
    metrics = _public_health_metric_summary(output_dir)
    forecast_summary = _forecast_table_summary(output_dir)

    if stem == "forecast_comparison":
        return (
            f"This EbloaSci comparison overlays candidate baseline forecasts for a {horizon}-step horizon. "
            f"Under the dataset context ({dataset_context}), divergence among models reveals structural uncertainty. "
            "Agreement implies a relatively stable short-horizon forecasting problem."
        )
    if stem == "aggregate_slice_performance":
        return (
            "This aggregate panel compares ensemble MAE across slices. It is the closest public-health analogue to the "
            "EbloaSci multi-slice experiment summary and shows whether model quality is stable across windows."
        )
    if stem == "aggregate_model_performance":
        return (
            "This aggregate model panel averages MAE across slices for each candidate forecaster. "
            "It helps identify whether one baseline is consistently strong or whether the ensemble is necessary for robustness."
        )
    if stem == "aggregate_horizon_profile":
        return (
            "This aggregate horizon profile shows how mean absolute error changes as the forecast horizon grows. "
            "For public-health forecasting, this is often more informative than a single summary MAE because short-horizon and longer-horizon decisions have different uses."
        )
    if stem == "aggregate_risk_overview":
        return (
            "This aggregate risk panel counts high-risk forecast steps per slice. "
            "It converts repeated slice experiments into a compact operational summary for public-health interpretation."
        )
    if stem == "aggregate_forecast_profile":
        return (
            "This aggregate forecast profile overlays ensemble forecasts from all slices. "
            "It shows how strongly the projected trajectory changes when the observation window is shifted."
        )
    if stem == "ensemble_forecast":
        return (
            f"This public-health ensemble panel summarizes the retained forecast trajectory and its approximate uncertainty width. {metrics}. "
            "The upper panel should be read as the operational short-horizon outlook, while the lower panel shows how quickly uncertainty expands across the horizon."
        )
    if stem == "daily_and_cumulative_forecast":
        if forecast_summary:
            return (
                f"This figure translates the {forecast_summary.get('forecast_days', horizon)}-step forecast into daily incident cases and projected cumulative cases. "
                f"Across {forecast_summary.get('first_forecast_date', 'the first forecast date')} to {forecast_summary.get('last_forecast_date', 'the final forecast date')}, "
                f"the model projects about {forecast_summary.get('total_forecast_cases', 0):.2f} additional cases, ending at "
                f"{forecast_summary.get('ending_cumulative_forecast', 0):.2f} cumulative cases. "
                f"The largest daily point forecast is {forecast_summary.get('peak_daily_forecast', 0):.2f} on {forecast_summary.get('peak_forecast_date', 'NA')}."
            )
        return "This figure converts the point forecast into a public-health table-style view: daily forecasted incident cases above and projected cumulative cases below."
    if stem == "forecast_distribution":
        return (
            "This EbloaSci distribution panel shows cross-model spread at selected forecast steps. "
            "Wider spread indicates greater forecast disagreement and should increase caution in public-health interpretation."
        )
    if stem == "preprocess_time_series":
        return "This EbloaSci preprocessing panel shows the raw target trajectory used for downstream forecasting and inspects level changes before model fitting."
    if stem == "preprocess_distribution":
        return "This EbloaSci distribution panel summarizes range, asymmetry, tails, and normality. For infectious-disease data, these views help distinguish sparse incidence behavior from smoother cumulative series."
    if stem == "preprocess_rolling_stats":
        return "This rolling-statistics panel highlights local level and volatility changes. In public-health surveillance, this is useful for spotting possible reporting bursts or regime-like shifts."
    if stem == "preprocess_autocorrelation":
        return "This autocorrelation panel shows lag structure. Strong low-lag dependence supports autoregressive and smoothing baselines for short-horizon outbreak forecasting."
    if stem == "preprocess_seasonal_decomposition":
        return "This seasonal decomposition panel is included when the series is long enough. It separates trend, seasonal, and residual components to support EbloaSci structure diagnosis."
    if stem == "preprocess_lag_scatter":
        return "This lag-scatter panel summarizes one-step persistence. Tight concentration along the diagonal indicates that recent observations strongly constrain near-term forecasts."
    if stem == "validation_model_performance":
        return "This validation panel compares candidate model MAE on the holdout window. It is the EbloaSci model selection diagnostic view."
    if stem == "validation_cv_scores":
        return "This ordered validation score panel highlights relative model ranking and how much separation exists between candidate forecasters."
    if stem == "horizon_error_profile":
        return (
            "This horizon-specific error panel shows whether candidate models degrade smoothly or sharply as the horizon extends. "
            "It is particularly useful in public-health settings where one-step or one-week-ahead utility may matter more than long-range accuracy."
        )
    if stem == "observed_forecast":
        return (
            f"This integrated panel overlays the observed {target} series and the forecast used downstream for calibration and review. "
            "It is the most direct view of whether forecast continuation is plausible relative to recent surveillance behavior."
        )
    if stem == "forecast_risk_trajectory":
        return (
            "This panel maps forecast values onto the configured public-health risk threshold. "
            "It is task-specific: threshold exceedance is an operational flag, not an automatic statement about severity."
        )
    if stem == "surveillance_overview":
        return (
            "This surveillance overview aligns the target with scaled contextual covariates and with step-to-step changes in the observed series. "
            "It is designed to look more like a surveillance figure than a generic time-series diagnostic and helps identify abrupt epidemiological or reporting shifts."
        )
    if stem.startswith("cases_vs_"):
        indicator = stem.replace("cases_vs_", "").replace("_", " ")
        return (
            f"This context-alignment panel compares case observations with `{indicator}`. "
            "The top panel shows whether the indicator shifts in tandem with cases over time, while the lower panel summarizes their cross-sectional association."
        )
    return (
        f"This figure supports public-health interpretation of {target} under the dataset context: {dataset_context}. "
        "It should be read together with the context card, evidence review, and forecast diagnostics."
    )


def build_public_health_visual_pdf_report(
    output_dir: str | Path,
    report_path: str | Path,
    config: dict[str, Any],
    narrative_markdown: str | None = None,
) -> str:
    """Create a public-health PDF report from EbloaSci and health-specific figures."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    apply_sci_style()
    output_path = Path(output_dir)
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    png_files = _ordered_pngs(list(output_path.glob("*.png")), PUBLIC_HEALTH_FIGURE_ORDER)
    if not png_files:
        return ""

    dataset_context = os.getenv(
        "EBLOASCI_DATASET_DESCRIPTION",
        config.get("dataset_description", "Public-health infectious disease surveillance time series."),
    )
    calibration = _load_json(output_path / "calibration_report.json")
    forecast_table_summary = _forecast_table_summary(output_path)
    forecast_report = _load_json(output_path / "ebloasci_forecast_report.json")
    context_cards_path = output_path / "context_cards.jsonl"
    context_summary = ""
    if context_cards_path.exists():
        try:
            first_line = context_cards_path.read_text(encoding="utf-8").splitlines()[0]
            context_summary = json.loads(first_line).get("context_summary", "")
        except Exception:
            context_summary = ""

    with PdfPages(target) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.patch.set_facecolor("white")
        fig.text(0.06, 0.86, "EbloaSci Public Health Forecast Report", fontsize=20, fontweight="bold", color=SCI_COLORS["ink"])
        fig.text(0.06, 0.79, _wrap(f"Dataset context: {dataset_context}", 95), fontsize=10.5, color=SCI_COLORS["ink"])
        if context_summary:
            fig.text(0.06, 0.66, _wrap(f"Context summary: {context_summary}", 95), fontsize=10.2, color=SCI_COLORS["ink"])
        if calibration:
            summary = (
                f"Forecast method: {calibration.get('forecast_method', 'unknown')}. "
                f"Mean point forecast={calibration.get('mean_point_forecast', 'NA')}. "
                f"Max point forecast={calibration.get('max_point_forecast', 'NA')}. "
                f"High-risk steps={calibration.get('high_risk_steps', 'NA')}."
            )
            fig.text(0.06, 0.57, _wrap(summary, 95), fontsize=10.8, color=SCI_COLORS["secondary"], fontweight="bold")
        if forecast_table_summary:
            table_summary = (
                f"Daily/cumulative forecast: {forecast_table_summary.get('forecast_days', 'NA')} days from "
                f"{forecast_table_summary.get('first_forecast_date', 'NA')} to {forecast_table_summary.get('last_forecast_date', 'NA')}; "
                f"additional cases={forecast_table_summary.get('total_forecast_cases', 0):.2f}; "
                f"ending cumulative={forecast_table_summary.get('ending_cumulative_forecast', 0):.2f}; "
                f"peak daily={forecast_table_summary.get('peak_daily_forecast', 0):.2f} on {forecast_table_summary.get('peak_forecast_date', 'NA')}."
            )
            fig.text(0.06, 0.51, _wrap(table_summary, 95), fontsize=10.2, color=SCI_COLORS["ink"])
        if forecast_report:
            candidates = ", ".join(forecast_report.get("candidate_models", [])[:8])
            if candidates:
                fig.text(0.06, 0.45, _wrap(f"EbloaSci candidate models: {candidates}", 95), fontsize=9.8, color=SCI_COLORS["ink"])
        if narrative_markdown:
            narrative_text = _plain_text_from_markdown(narrative_markdown)
            fig.text(0.06, 0.24, _wrap(narrative_text[:1250], 105), fontsize=9.2, color=SCI_COLORS["ink"])
        fig.text(0.06, 0.12, f"Figures included: {len(png_files)}", fontsize=10, color=SCI_COLORS["muted"])
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for png_path in png_files:
            caption = _public_health_caption_for(png_path, config, output_path)
            image = plt.imread(png_path)

            fig = plt.figure(figsize=(11.7, 8.3))
            fig.patch.set_facecolor("white")
            ax_img = fig.add_axes([0.04, 0.12, 0.62, 0.78])
            ax_txt = fig.add_axes([0.70, 0.16, 0.26, 0.70])
            ax_img.imshow(image)
            ax_img.axis("off")
            ax_txt.axis("off")

            title = png_path.stem.replace("_", " ").title()
            fig.text(0.04, 0.94, title, fontsize=14, fontweight="bold", color=SCI_COLORS["ink"])
            ax_txt.text(
                0,
                1,
                _wrap(caption, 42),
                va="top",
                ha="left",
                fontsize=10,
                color=SCI_COLORS["ink"],
                linespacing=1.35,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    return str(target)


def build_llm_final_report(
    output_dir: str | Path,
    report_path: str | Path,
    config: dict[str, Any],
    run_summary: dict[str, Any],
) -> str:
    """Use the configured LLM once to write the final scientific report."""
    if os.getenv("EBLOASCI_QWEN_FINAL_REPORT", "true").lower() not in {"1", "true", "yes", "on"}:
        return ""
    _append_extra_site_packages()
    from langchain_core.messages import HumanMessage

    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    dataset_context = os.getenv(
        "EBLOASCI_DATASET_DESCRIPTION",
        config.get(
            "dataset_description",
            "EbloaSci ebola virus disease surveillance series; target column represents incident cases.",
        ),
    )

    output_path = Path(output_dir)
    figure_counts = {}
    for png_path in output_path.glob("slice_*/*.png"):
        figure_counts[png_path.stem] = figure_counts.get(png_path.stem, 0) + 1

    agg = run_summary.get("aggregated_results", {})
    test_metrics = agg.get("test_metrics", {})
    aggregation_info = agg.get("aggregation_info", {})

    compact_payload = {
        "dataset_context": dataset_context,
        "target_column": config.get("value_column", "value"),
        "horizon": config.get("horizon"),
        "num_slices": aggregation_info.get("num_slices"),
        "aggregation_method": aggregation_info.get("aggregation_method"),
        "test_metrics": test_metrics,
        "figure_counts": figure_counts,
        "analysis_results": [
            result.get("analysis_result")
            for result in run_summary.get("all_results", [])[:5]
        ],
    }

    prompt = f"""
You are the final Reporter Agent for a scientific time-series forecasting study.

Write a polished Markdown report for researchers. Use the evidence below, and do not invent future numeric values.

Required structure:
# EbloaSci Time Series Forecasting Report
## Dataset and Target
## Observed Temporal Dynamics
## Model Behavior and Forecast Performance
## Interpretation of Uncertainty
## Figure Guide
## Limitations
## Reproducibility Notes

Evidence payload:
{json.dumps(compact_payload, ensure_ascii=False, default=str, indent=2)}

Writing requirements:
- Use concise academic prose.
- Discuss what the observed OT dynamics imply for transformer thermal stability.
- Compare ensemble performance with individual baselines using the provided metrics.
- Explain why figures such as rolling statistics, ACF/PACF, decomposition, and forecast intervals matter.
- Do not claim causality beyond the data.
- Do not invent new experiments or future values.
"""

    llm = create_chat_llm(
        model=os.getenv("EBLOASCI_LLM_MODEL", config.get("llm_model", "Qwen3-8B")),
        temperature=0.1,
        max_tokens=int(os.getenv("EBLOASCI_FINAL_REPORT_MAX_TOKENS", "1600")),
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    content = getattr(response, "content", "").strip()
    if not content:
        return ""
    target.write_text(content, encoding="utf-8")
    return content
