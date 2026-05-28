from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _append_extra_site_packages() -> None:
    default_path = "/root/baichuan-env/lib/python3.13/site-packages"
    extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", default_path)
    for raw_path in extra_paths.split(os.pathsep):
        candidate = raw_path.strip()
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.append(candidate)


_append_extra_site_packages()

from agentic_ext.agents.calibration_risk_agent import CalibrationRiskAgent
from agentic_ext.agents.collector_agent import CollectorAgent
from agentic_ext.agents.epi_feature_agent import EpiFeatureAgent
from agentic_ext.agents.epi_context_agent import EpiContextAgent
from agentic_ext.agents.evidence_reviewer_agent import EvidenceReviewerAgent
from agentic_ext.agents.medical_report_agent import MedicalReportAgent
from agentic_ext.agents.model_strategy_agent import ModelStrategyAgent
from agentic_ext.agents.text_signal_agent import TextSignalAgent
from agentic_ext.agents.ebloasci_diagnostics_agent import EbloaSciDiagnosticsAgent
from agentic_ext.agents.public_health_forecast_agent import PublicHealthForecastAgent
from agentic_ext.tools.config_utils import task_from_config
from agentic_ext.tools.evidence_schema import write_json
from ebloasci_core.utils.data_utils import DataSplitter


def _build_public_health_pdf(task_config_path: str, output_dir: str, report_markdown: str) -> str:
    ebloasci_path = Path(__file__).resolve().parents[1] / ".." / "ebloasci_core"
    ebloasci_path = ebloasci_path.resolve()
    if str(ebloasci_path) not in sys.path:
        sys.path.append(str(ebloasci_path))
    from utils.pdf_report import build_public_health_visual_pdf_report

    config = task_from_config(task_config_path)
    dataset_description = config.get("dataset_description")
    if dataset_description:
        os.environ["EBLOASCI_DATASET_DESCRIPTION"] = str(dataset_description)
    return build_public_health_visual_pdf_report(
        output_dir=output_dir,
        report_path=Path(output_dir) / "ebloasci_visual_report.pdf",
        config=config,
        narrative_markdown=report_markdown,
    )


def _build_experiment_pdf(task_config_path: str, output_dir: str, report_markdown: str, run_summary: dict[str, Any]) -> str:
    ebloasci_path = Path(__file__).resolve().parents[1] / ".." / "ebloasci_core"
    ebloasci_path = ebloasci_path.resolve()
    if str(ebloasci_path) not in sys.path:
        sys.path.append(str(ebloasci_path))
    from utils.pdf_report import build_visual_pdf_report

    config = task_from_config(task_config_path)
    dataset_description = config.get("dataset_description")
    if dataset_description:
        os.environ["EBLOASCI_DATASET_DESCRIPTION"] = str(dataset_description)
    return build_visual_pdf_report(
        output_dir=output_dir,
        report_path=Path(output_dir) / "ebloasci_experiment_visual_report.pdf",
        config=config,
        run_summary=run_summary,
        narrative_markdown=report_markdown,
    )


def _bool_env(name: str, default: bool) -> bool:
    return os.getenv(name, str(default).lower()).lower() in {"1", "true", "yes", "on"}


def _copy_shared_artifacts(root_dir: Path, target_dir: Path) -> None:
    for name in [
        "collector_report.json",
        "evidence_store.jsonl",
        "context_cards.jsonl",
        "text_signal_report.json",
        "text_signal_table.csv",
        "self_correction_params.json",
        "self_correction_report.json",
        "forecast_revision_table.csv",
        "forecast_revision_summary.md",
    ]:
        source = root_dir / name
        if source.exists():
            shutil.copy2(source, target_dir / name)


def _load_task_dataframe(task_config_path: str) -> tuple[dict[str, Any], pd.DataFrame]:
    task = task_from_config(task_config_path)
    data_path = Path(str(task.get("data_path", "")))
    if not data_path.exists():
        raise FileNotFoundError(f"Task data not found: {data_path}")

    df = pd.read_csv(data_path, encoding="utf-8-sig")
    target_column = str(task.get("target_column", "value"))
    date_column = str(task.get("date_column", "date"))
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in {data_path}")

    df[target_column] = pd.to_numeric(df[target_column], errors="coerce")
    df = df.dropna(subset=[target_column]).copy()
    if date_column in df.columns:
        parsed = pd.to_datetime(df[date_column], errors="coerce")
        if parsed.notna().sum() >= max(2, len(df) // 2):
            df[date_column] = parsed
            df = df.sort_values(date_column).reset_index(drop=True)
            df.index = pd.DatetimeIndex(df[date_column])
        else:
            df = df.reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    return task, df


def _value_frame(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    out = pd.DataFrame({"value": pd.to_numeric(df[target_column], errors="coerce")}, index=df.index)
    return out.dropna()


def _series_payload(df: pd.DataFrame, target_column: str, date_column: str) -> dict[str, Any]:
    working = df.copy()
    values = pd.to_numeric(working[target_column], errors="coerce")
    valid = values.notna()
    working = working.loc[valid].copy()
    values = values.loc[valid].astype(float)

    dates: list[str] = []
    if date_column in working.columns:
        for value in working[date_column].tolist():
            if pd.isna(value):
                dates.append("")
            elif hasattr(value, "isoformat"):
                dates.append(value.isoformat())
            else:
                dates.append(str(value))
    elif isinstance(working.index, pd.DatetimeIndex):
        dates = [idx.isoformat() for idx in working.index]
    else:
        dates = [str(i) for i in range(len(working))]

    rows = []
    for idx, row in working.iterrows():
        record = {key: (value.isoformat() if hasattr(value, "isoformat") else value) for key, value in row.to_dict().items()}
        if date_column not in record:
            record[date_column] = idx.isoformat() if hasattr(idx, "isoformat") else str(idx)
        rows.append(record)

    return {"dates": dates, "values": values.to_numpy(dtype=float), "rows": rows}


def _feature_dataframe(feature_report: dict[str, Any], fallback_df: pd.DataFrame, task: dict[str, Any]) -> pd.DataFrame:
    feature_path = feature_report.get("feature_path")
    if feature_path and Path(feature_path).exists():
        df = pd.read_csv(feature_path, encoding="utf-8-sig")
        date_column = str(task.get("date_column", "date"))
        if date_column in df.columns:
            parsed = pd.to_datetime(df[date_column], errors="coerce")
            if parsed.notna().sum() > 0:
                df[date_column] = parsed
                df = df.sort_values(date_column).reset_index(drop=True)
        return df
    return fallback_df.copy()


def _create_slices(task: dict[str, Any], df: pd.DataFrame, requested_slices: int) -> list[dict[str, Any]]:
    lookback = int(task.get("lookback", 30))
    horizon = int(task.get("horizon", 30))
    model_target = str(task.get("model_target_column", task.get("target_column", "value")))
    ts_frame = _value_frame(df, model_target)
    try:
        slices = DataSplitter.create_slices(ts_frame, max(1, requested_slices), lookback, horizon)
        adaptive = False
    except ValueError:
        total = len(df)
        adaptive_horizon = min(horizon, max(1, total // (max(1, requested_slices) + 1)))
        adaptive_lookback = min(lookback, max(3, total - adaptive_horizon - max(0, requested_slices - 1)))
        adaptive_lookback = min(adaptive_lookback, max(3, total - adaptive_horizon))
        max_start = max(0, total - adaptive_lookback - adaptive_horizon)
        if adaptive_horizon <= 0 or adaptive_lookback <= 0 or total < adaptive_lookback + adaptive_horizon:
            raise
        start_count = min(max(1, requested_slices), max_start + 1)
        starts = np.linspace(0, max_start, num=start_count, dtype=int).tolist()
        slices = []
        for slice_id, start in enumerate(starts):
            validation_start = int(start)
            validation_end = validation_start + adaptive_lookback
            test_start = validation_end
            test_end = test_start + adaptive_horizon
            slices.append(
                {
                    "validation": ts_frame.iloc[validation_start:validation_end],
                    "test": ts_frame.iloc[test_start:test_end],
                    "slice_id": slice_id,
                    "validation_start": validation_start,
                    "validation_end": validation_end,
                    "test_start": test_start,
                    "test_end": test_end,
                    "adaptive_lookback": adaptive_lookback,
                    "adaptive_horizon": adaptive_horizon,
                }
            )
        adaptive = True
    slice_specs: list[dict[str, Any]] = []
    for raw in slices:
        slice_specs.append(
            {
                "slice_id": int(raw["slice_id"]),
                "validation_start": int(raw["validation_start"]),
                "validation_end": int(raw["validation_end"]),
                "test_start": int(raw["test_start"]),
                "test_end": int(raw["test_end"]),
                "slice_mode": "adaptive_short_series" if adaptive else "standard",
                "effective_lookback": int(raw.get("adaptive_lookback", lookback)),
                "effective_horizon": int(raw.get("adaptive_horizon", horizon)),
                "validation_df": df.iloc[int(raw["validation_start"]) : int(raw["validation_end"])].copy(),
                "test_df": df.iloc[int(raw["test_start"]) : int(raw["test_end"])].copy(),
            }
        )
    return slice_specs


def _aggregate_metrics(slice_results: list[dict[str, Any]]) -> dict[str, Any]:
    metric_pool: dict[str, dict[str, list[float]]] = {}
    horizon_pool: dict[str, dict[str, dict[str, list[float]]]] = {}
    slice_summaries: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []

    for result in slice_results:
        calibration = result.get("calibration_report", {})
        forecast = result.get("ebloasci_forecast_report", {})
        test_metrics = forecast.get("test_metrics", {})
        horizon_metrics = forecast.get("horizon_test_metrics", {})
        for model_name, metric_values in test_metrics.items():
            model_pool = metric_pool.setdefault(model_name, {})
            for metric_name, metric_value in metric_values.items():
                if metric_value is None:
                    continue
                model_pool.setdefault(metric_name, []).append(float(metric_value))
        for model_name, horizon_values in horizon_metrics.items():
            model_pool = horizon_pool.setdefault(model_name, {})
            for horizon_key, metric_values in horizon_values.items():
                horizon_metric_pool = model_pool.setdefault(horizon_key, {})
                for metric_name, metric_value in metric_values.items():
                    if metric_value is None:
                        continue
                    horizon_metric_pool.setdefault(metric_name, []).append(float(metric_value))

        slice_summary = {
            "slice_id": result["slice_id"],
            "slice_dir": result["slice_dir"],
            "slice_mode": result.get("slice_metadata", {}).get("slice_mode", "standard"),
            "high_risk_steps": calibration.get("high_risk_steps", 0),
            "mean_point_forecast": calibration.get("mean_point_forecast"),
            "max_point_forecast": calibration.get("max_point_forecast"),
            "ensemble_test_metrics": test_metrics.get("ensemble", {}),
            "ensemble_horizon_metrics": horizon_metrics.get("ensemble", {}),
            "visualizations": calibration.get("visualizations", []),
        }
        slice_summaries.append(slice_summary)
        all_results.append(
            {
                "slice_id": result["slice_id"],
                "slice_metadata": result.get("slice_metadata", {}),
                "analysis_result": result.get("analysis_report", {}),
                "forecast_result": forecast,
                "calibration_report": calibration,
                "evidence_review_report": result.get("evidence_review_report", {}),
            }
        )

    aggregated_test_metrics = {
        model_name: {metric_name: float(np.mean(values)) for metric_name, values in metric_group.items() if values}
        for model_name, metric_group in metric_pool.items()
    }
    aggregated_horizon_metrics = {
        model_name: {
            horizon_key: {
                metric_name: float(np.mean(metric_values))
                for metric_name, metric_values in metric_group.items()
                if metric_values
            }
            for horizon_key, metric_group in horizon_group.items()
        }
        for model_name, horizon_group in horizon_pool.items()
    }
    return {
        "aggregation_info": {
            "num_slices": len(slice_results),
            "aggregation_method": "mean_over_slices",
        },
        "slice_summaries": slice_summaries,
        "test_metrics": aggregated_test_metrics,
        "horizon_test_metrics": aggregated_horizon_metrics,
    }, all_results


def _create_aggregate_visualizations(output_dir: Path, aggregate: dict[str, Any], slice_results: list[dict[str, Any]]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    visualizations: list[str] = []
    slice_ids = [f"slice_{item['slice_id']:03d}" for item in aggregate.get("slice_summaries", [])]
    ensemble_mae = [item.get("ensemble_test_metrics", {}).get("mae", np.nan) for item in aggregate.get("slice_summaries", [])]
    risk_counts = [item.get("high_risk_steps", 0) for item in aggregate.get("slice_summaries", [])]

    if slice_ids and any(np.isfinite(value) for value in ensemble_mae):
        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        ax.bar(slice_ids, ensemble_mae, color="#0f4c81", alpha=0.85)
        ax.set_title("Ensemble MAE Across Slices")
        ax.set_xlabel("Slice")
        ax.set_ylabel("MAE")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        path = output_dir / "aggregate_slice_performance.png"
        fig.savefig(path, bbox_inches="tight")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        visualizations.append(str(path))

    model_metrics = aggregate.get("test_metrics", {})
    if model_metrics:
        ordered = [(name, values.get("mae", np.nan)) for name, values in model_metrics.items()]
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        ax.bar([name for name, _ in ordered], [mae for _, mae in ordered], color=["#0f4c81", "#c0392b", "#2e7d32", "#b8860b", "#6f5aa7"][: len(ordered)], alpha=0.84)
        ax.set_title("Mean MAE by Model")
        ax.set_xlabel("Model")
        ax.set_ylabel("Mean MAE")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        path = output_dir / "aggregate_model_performance.png"
        fig.savefig(path, bbox_inches="tight")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        visualizations.append(str(path))

    horizon_metrics = aggregate.get("horizon_test_metrics", {})
    if horizon_metrics:
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        preferred_models = [name for name in ["ensemble"] if name in horizon_metrics]
        non_ensemble = [name for name in horizon_metrics.keys() if name != "ensemble"]
        non_ensemble = sorted(non_ensemble, key=lambda name: horizon_metrics[name].get("h1", {}).get("mae", np.inf))[:3]
        ordered_models = preferred_models + non_ensemble
        palette = {
            "ensemble": "#c0392b",
            "m1": "#0f4c81",
            "m2": "#2e7d32",
            "m3": "#b8860b",
        }
        for idx, model_name in enumerate(ordered_models):
            model_horizons = horizon_metrics.get(model_name, {})
            x = sorted(int(key[1:]) for key in model_horizons.keys() if key.startswith("h"))
            y = [float(model_horizons[f"h{h}"].get("mae", np.nan)) for h in x]
            color = palette["ensemble"] if model_name == "ensemble" else palette.get(f"m{idx}", "#6f5aa7")
            ax.plot(x, y, marker="o", linewidth=2.4 if model_name == "ensemble" else 1.8, color=color, label=model_name)
        ax.set_title("Mean Horizon-Specific MAE")
        ax.set_xlabel("Forecast horizon")
        ax.set_ylabel("MAE")
        ax.legend(frameon=False, ncol=2, loc="upper left")
        fig.tight_layout()
        path = output_dir / "aggregate_horizon_profile.png"
        fig.savefig(path, bbox_inches="tight")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        visualizations.append(str(path))

    if slice_ids:
        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        ax.bar(slice_ids, risk_counts, color="#b13f2a", alpha=0.84)
        ax.set_title("High-Risk Steps Across Slices")
        ax.set_xlabel("Slice")
        ax.set_ylabel("High-risk steps")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        path = output_dir / "aggregate_risk_overview.png"
        fig.savefig(path, bbox_inches="tight")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        visualizations.append(str(path))

    return visualizations


def _write_experiment_markdown(
    output_dir: Path,
    task: dict[str, Any],
    collector_report: dict[str, Any],
    context_cards: list[dict[str, Any]],
    aggregate: dict[str, Any],
) -> str:
    slice_count = aggregate.get("aggregation_info", {}).get("num_slices", 0)
    ensemble_metrics = aggregate.get("test_metrics", {}).get("ensemble", {})
    ensemble_horizon_metrics = aggregate.get("horizon_test_metrics", {}).get("ensemble", {})
    model_metric_lines = []
    for model_name, metrics in aggregate.get("test_metrics", {}).items():
        model_metric_lines.append(f"- {model_name}: {_metric_str(metrics)}")
    ensemble_horizon_lines = _horizon_metric_lines(ensemble_horizon_metrics)
    context_summary = context_cards[0].get("context_summary", "No context summary available.") if context_cards else "No context summary available."
    summary_lines = []
    for item in aggregate.get("slice_summaries", []):
        horizon_fragment = ""
        if item.get("ensemble_horizon_metrics"):
            first_horizon = sorted(item["ensemble_horizon_metrics"].keys(), key=lambda key: int(str(key).lstrip("h")))[0]
            horizon_fragment = f", {first_horizon} MAE={item['ensemble_horizon_metrics'][first_horizon].get('mae', 'NA')}"
        summary_lines.append(
            f"- slice_{item['slice_id']:03d}: mode={item.get('slice_mode', 'standard')}, "
            f"high-risk steps={item.get('high_risk_steps', 0)}, "
            f"mean forecast={item.get('mean_point_forecast', 'NA')}, "
            f"ensemble MAE={item.get('ensemble_test_metrics', {}).get('mae', 'NA')}{horizon_fragment}"
        )

    markdown = f"""# Public Health Multi-Slice Forecast Experiment Report

## Executive Summary
This run executed a EbloaSci public-health forecasting experiment for `{task.get('task_name')}` across `{slice_count}` slices. The workflow emphasizes diagnostics, model comparison, slice-level forecasting, and aggregated interpretation, while retaining public-health context and evidence review.

## Data And Surveillance Context
Domain: `{task.get('task_domain')}`
Region: `{task.get('region')}`
Target: `{task.get('target_column')}`
Data path: `{task.get('data_path')}`

Context summary:
{context_summary}

Collector summary:
- total_sources={collector_report.get('total_sources')}
- loaded_sources={collector_report.get('loaded_sources')}
- skipped_sources={collector_report.get('skipped_sources')}
- failed_sources={collector_report.get('failed_sources')}

## Aggregate Forecast Performance
- Ensemble MSE: {ensemble_metrics.get('mse', 'NA')}
- Ensemble MAE: {ensemble_metrics.get('mae', 'NA')}
- Ensemble MAPE: {ensemble_metrics.get('mape', 'NA')}
- Aggregation method: `{aggregate.get('aggregation_info', {}).get('aggregation_method', 'unknown')}`

### Aggregate Model Metrics
{chr(10).join(model_metric_lines) if model_metric_lines else '- No aggregate model metrics available.'}

### Aggregate Horizon Metrics For Ensemble
{chr(10).join(ensemble_horizon_lines) if ensemble_horizon_lines else '- No horizon-specific metrics available.'}

## Slice Summaries
{chr(10).join(summary_lines) if summary_lines else '- No slice summaries available.'}

## Interpretation
The multi-slice design is intended to support EbloaSci robustness checks: each slice produces its own diagnostics, forecast comparison, and review outputs, and the aggregate summary reflects robustness across observation windows rather than a single fit.

## Limitations
- Numerical forecasts remain deterministic and tool-based; LLMs do not generate case counts.
- Slice-level risk interpretation depends on the configured threshold and available local evidence.
- Very short surveillance datasets may support fewer usable slices than requested.

## Disclaimer
{task.get('report_disclaimer', 'Research support only.')}
"""
    path = output_dir / "ebloasci_experiment_report.md"
    path.write_text(markdown, encoding="utf-8")
    return markdown


def _timestamped_name(prefix: str, suffix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{suffix}"


def _metric_str(metrics: dict[str, Any]) -> str:
    if not metrics:
        return "MSE=NA, MAE=NA, MAPE=NA"
    mse = metrics.get("mse")
    mae = metrics.get("mae")
    mape = metrics.get("mape")
    mse_text = f"{float(mse):.4f}" if mse is not None else "NA"
    mae_text = f"{float(mae):.4f}" if mae is not None else "NA"
    mape_text = f"{float(mape):.2f}%" if mape is not None else "NA"
    return f"MSE={mse_text}, MAE={mae_text}, MAPE={mape_text}"


def _horizon_metric_lines(horizon_metrics: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for horizon_key, metrics in sorted(horizon_metrics.items(), key=lambda item: int(str(item[0]).lstrip("h"))):
        mae = metrics.get("mae")
        mse = metrics.get("mse")
        mape = metrics.get("mape")
        mse_text = f"{float(mse):.4f}" if mse is not None else "NA"
        mae_text = f"{float(mae):.4f}" if mae is not None else "NA"
        mape_text = f"{float(mape):.2f}%" if mape is not None else "NA"
        lines.append(f"- {horizon_key}: MSE={mse_text}, MAE={mae_text}, MAPE={mape_text}")
    return lines


def _run_single_pipeline(
    args: argparse.Namespace,
    task: dict[str, Any],
    output_dir: Path,
    collector_report: dict[str, Any],
) -> None:
    context_cards = EpiContextAgent(args.task_config).run(str(output_dir / "evidence_store.jsonl"), str(output_dir))
    print(f"Context cards generated: {len(context_cards)}")
    _, raw_df = _load_task_dataframe(args.task_config)
    text_signal_report = TextSignalAgent(args.task_config).run(str(output_dir / "evidence_store.jsonl"), str(output_dir), data_override=raw_df)
    print(f"Text signals generated: {text_signal_report.get('signal_table_path', '')}")
    feature_report = EpiFeatureAgent(args.task_config).run(str(output_dir), data_override=raw_df, text_signal_path=text_signal_report.get("signal_table_path"))
    print(f"Epi features generated: {feature_report.get('feature_path', '')}")
    task["model_target_column"] = str(feature_report.get("model_target_column", task.get("target_column", "value")))
    feature_df = _feature_dataframe(feature_report, raw_df, task)
    model_target = str(feature_report.get("model_target_column", task.get("target_column", "value")))
    date_column = str(task.get("date_column", "date"))
    full_series = _series_payload(feature_df, model_target, date_column)

    diagnostics_report = EbloaSciDiagnosticsAgent(args.task_config).run(
        str(output_dir),
        data_override=_value_frame(feature_df, model_target),
        slice_metadata={"scope": "root", "target_mode": feature_report.get("target_mode", "incidence")},
    )
    print(f"EbloaSci diagnostics generated: {len(diagnostics_report.get('visualizations', []))} figures")
    model_strategy = ModelStrategyAgent(args.task_config).run(
        str(output_dir),
        series_payload=full_series,
        feature_report=feature_report,
        context_cards=context_cards,
        diagnostics_report=diagnostics_report,
        slice_metadata={"scope": "root", "target_mode": feature_report.get("target_mode", "incidence")},
    )
    print(
        "Model strategy: "
        f"backend={model_strategy.get('preferred_backend', 'auto')} | "
        f"mode={model_strategy.get('recommended_mode', 'unknown')} | "
        f"candidates={model_strategy.get('candidate_model_families', [])}"
    )

    forecast_path = args.forecast_path or None
    if forecast_path is None and not args.skip_ebloasci_bridge:
        ebloasci_report = PublicHealthForecastAgent(args.task_config).run(
            str(output_dir),
            series_override=full_series,
            slice_metadata={"scope": "root", "target_mode": feature_report.get("target_mode", "incidence")},
            strategy_override=model_strategy,
        )
        forecast_path = ebloasci_report["point_forecast_path"]
        print(f"EbloaSci forecast written: {forecast_path}")
        print(f"EbloaSci models: {ebloasci_report.get('selected_models', [])}")
        for model_name, metrics in ebloasci_report.get("test_metrics", {}).items():
            print(f"{model_name}: {_metric_str(metrics)}")

    calibration_report = CalibrationRiskAgent(args.task_config).run(forecast_path, str(output_dir), observed_override=full_series)
    print(f"Calibration report: {calibration_report}")

    review_report = EvidenceReviewerAgent(args.task_config).run(str(output_dir))
    print(f"Evidence review passed: {review_report['passed']}")

    report_markdown = MedicalReportAgent(args.task_config).run(str(output_dir))
    print(f"Medical report written: {output_dir / 'medical_forecast_report.md'}")

    if _bool_env("EBLOASCI_GENERATE_PUBLIC_HEALTH_VISUAL_PDF", True):
        _build_public_health_pdf(args.task_config, str(output_dir), report_markdown)
        print(f"Public health visual PDF written: {output_dir / 'ebloasci_visual_report.pdf'}")


def _run_multi_slice_pipeline(
    args: argparse.Namespace,
    task: dict[str, Any],
    output_dir: Path,
    collector_report: dict[str, Any],
    requested_slices: int,
) -> None:
    context_cards = EpiContextAgent(args.task_config).run(str(output_dir / "evidence_store.jsonl"), str(output_dir))
    print(f"Context cards generated: {len(context_cards)}")
    _, raw_df = _load_task_dataframe(args.task_config)
    text_signal_report = TextSignalAgent(args.task_config).run(str(output_dir / "evidence_store.jsonl"), str(output_dir), data_override=raw_df)
    print(f"Text signals generated: {text_signal_report.get('signal_table_path', '')}")
    feature_report = EpiFeatureAgent(args.task_config).run(str(output_dir), data_override=raw_df, text_signal_path=text_signal_report.get("signal_table_path"))
    print(f"Epi features generated: {feature_report.get('feature_path', '')}")
    task["model_target_column"] = str(feature_report.get("model_target_column", task.get("target_column", "value")))
    full_df = _feature_dataframe(feature_report, raw_df, task)
    slice_specs = _create_slices(task, full_df, requested_slices)
    if len(slice_specs) <= 1:
        print("Insufficient data for multi-slice experiment; falling back to single-run mode.")
        _run_single_pipeline(args, task, output_dir, collector_report)
        return

    model_target = str(feature_report.get("model_target_column", task.get("target_column", "value")))
    date_column = str(task.get("date_column", "date"))
    root_series = _series_payload(full_df, model_target, date_column)
    diagnostics_report = EbloaSciDiagnosticsAgent(args.task_config).run(
        str(output_dir),
        data_override=_value_frame(full_df, model_target),
        slice_metadata={"scope": "root", "target_mode": feature_report.get("target_mode", "incidence")},
    )
    print(f"Root EbloaSci diagnostics generated: {len(diagnostics_report.get('visualizations', []))} figures")
    root_strategy = ModelStrategyAgent(args.task_config).run(
        str(output_dir),
        series_payload=root_series,
        feature_report=feature_report,
        context_cards=context_cards,
        diagnostics_report=diagnostics_report,
        slice_metadata={"scope": "root", "target_mode": feature_report.get("target_mode", "incidence")},
    )
    print(
        "Root model strategy: "
        f"backend={root_strategy.get('preferred_backend', 'auto')} | "
        f"mode={root_strategy.get('recommended_mode', 'unknown')} | "
        f"candidates={root_strategy.get('candidate_model_families', [])}"
    )
    root_ebloasci_report = PublicHealthForecastAgent(args.task_config).run(
        str(output_dir),
        series_override=root_series,
        slice_metadata={"scope": "root", "target_mode": feature_report.get("target_mode", "incidence")},
        strategy_override=root_strategy,
    )
    root_forecast_path = root_ebloasci_report["point_forecast_path"]
    print(f"Root EbloaSci forecast written: {root_forecast_path}")
    print(f"Root EbloaSci models: {root_ebloasci_report.get('selected_models', [])}")
    for model_name, metrics in root_ebloasci_report.get("test_metrics", {}).items():
        print(f"Root {model_name}: {_metric_str(metrics)}")
    root_calibration = CalibrationRiskAgent(args.task_config).run(root_forecast_path, str(output_dir), observed_override=root_series)
    print(f"Root calibration report: {root_calibration}")
    root_review = EvidenceReviewerAgent(args.task_config).run(str(output_dir))
    print(f"Root evidence review passed: {root_review['passed']}")
    root_report_markdown = MedicalReportAgent(args.task_config).run(str(output_dir))
    print(f"Root medical report written: {output_dir / 'medical_forecast_report.md'}")

    print(f"Processing {len(slice_specs)} slices with EbloaSci public-health workflow...")
    slice_results: list[dict[str, Any]] = []
    target_column = model_target
    date_column = str(task.get("date_column", "date"))

    for position, spec in enumerate(slice_specs, start=1):
        slice_dir = output_dir / f"slice_{spec['slice_id']:03d}"
        slice_dir.mkdir(parents=True, exist_ok=True)
        _copy_shared_artifacts(output_dir, slice_dir)
        slice_metadata = {
            "slice_id": spec["slice_id"],
            "slice_rank": position,
            "num_slices": len(slice_specs),
            "validation_start": spec["validation_start"],
            "validation_end": spec["validation_end"],
            "test_start": spec["test_start"],
            "test_end": spec["test_end"],
            "slice_mode": spec["slice_mode"],
            "effective_lookback": spec["effective_lookback"],
            "effective_horizon": spec["effective_horizon"],
        }

        validation_payload = _series_payload(spec["validation_df"], target_column, date_column)
        test_payload = _series_payload(spec["test_df"], target_column, date_column)
        diagnostics = EbloaSciDiagnosticsAgent(args.task_config).run(
            str(slice_dir),
            data_override=_value_frame(spec["validation_df"], target_column),
            slice_metadata=slice_metadata,
        )
        model_strategy = ModelStrategyAgent(args.task_config).run(
            str(slice_dir),
            series_payload=validation_payload,
            feature_report=feature_report,
            context_cards=context_cards,
            diagnostics_report=diagnostics,
            slice_metadata=slice_metadata,
        )
        ebloasci_report = PublicHealthForecastAgent(args.task_config).run(
            str(slice_dir),
            series_override=validation_payload,
            test_series_override=test_payload,
            slice_metadata=slice_metadata,
            strategy_override=model_strategy,
        )
        calibration = CalibrationRiskAgent(args.task_config).run(
            ebloasci_report["point_forecast_path"],
            str(slice_dir),
            observed_override=validation_payload,
        )
        review = EvidenceReviewerAgent(args.task_config).run(str(slice_dir))
        report_markdown = MedicalReportAgent(args.task_config).run(str(slice_dir))
        if _bool_env("EBLOASCI_GENERATE_PUBLIC_HEALTH_VISUAL_PDF", True):
            _build_public_health_pdf(args.task_config, str(slice_dir), report_markdown)

        print(
            f"Processed slice {position}/{len(slice_specs)} "
            f"(slice_{spec['slice_id']:03d}) | "
            f"models={ebloasci_report.get('selected_models', [])} | "
            f"strategy_backend={model_strategy.get('preferred_backend', 'auto')} | "
            f"figures={len(calibration.get('visualizations', []))} | "
            f"high_risk={calibration.get('high_risk_steps', 0)} | "
            f"ensemble_mae={ebloasci_report.get('test_metrics', {}).get('ensemble', {}).get('mae', 'NA')}"
        )
        slice_results.append(
            {
                "slice_id": spec["slice_id"],
                "slice_dir": str(slice_dir),
                "slice_metadata": slice_metadata,
                "analysis_report": json.loads((slice_dir / "ebloasci_analysis_report.json").read_text(encoding="utf-8")),
                "ebloasci_forecast_report": json.loads((slice_dir / "ebloasci_forecast_report.json").read_text(encoding="utf-8")),
                "calibration_report": calibration,
                "evidence_review_report": review,
            }
        )

    aggregate, all_results = _aggregate_metrics(slice_results)
    aggregate_visualizations = _create_aggregate_visualizations(output_dir, aggregate, slice_results)
    aggregate["aggregate_visualizations"] = aggregate_visualizations

    complete_payload = {
        "task": task,
        "collector_report": collector_report,
        "context_card_count": len(context_cards),
        "root_run": {
            "ebloasci_forecast_report_path": str(output_dir / "ebloasci_forecast_report.json"),
            "calibration_report_path": str(output_dir / "calibration_report.json"),
            "medical_report_path": str(output_dir / "medical_forecast_report.md"),
        },
        "aggregated_results": aggregate,
        "all_results": all_results,
    }
    timestamped_complete = output_dir / _timestamped_name("complete_public_health_experiment_report", ".json")
    timestamped_aggregate = output_dir / _timestamped_name("aggregated_public_health_forecast_results", ".json")
    write_json(output_dir / "complete_ebloasci_experiment_report.json", complete_payload)
    write_json(timestamped_complete, complete_payload)
    write_json(output_dir / "aggregated_ebloasci_forecast_results.json", aggregate)
    write_json(timestamped_aggregate, aggregate)

    report_markdown = _write_experiment_markdown(output_dir, task, collector_report, context_cards, aggregate)
    _build_experiment_pdf(args.task_config, str(output_dir), report_markdown, complete_payload)
    if _bool_env("EBLOASCI_GENERATE_PUBLIC_HEALTH_VISUAL_PDF", True):
        _build_public_health_pdf(args.task_config, str(output_dir), root_report_markdown or report_markdown)

    print("Aggregated public-health experiment completed.")
    print(f"Aggregate report written: {output_dir / 'complete_ebloasci_experiment_report.json'}")
    print(f"Aggregate metrics written: {output_dir / 'aggregated_ebloasci_forecast_results.json'}")
    print(f"Experiment report written: {output_dir / 'ebloasci_experiment_report.md'}")
    print(f"Experiment PDF written: {output_dir / 'ebloasci_experiment_visual_report.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EbloaSci forecasting pipeline.")
    parser.add_argument("--task_config", default="agentic_ext/configs/task_ebloa.yaml")
    parser.add_argument("--collector_config", default="agentic_ext/configs/collector.yaml")
    parser.add_argument("--manifest", default="data/tasks/public_health/datasets/ebloa/01_initial_case/sources_manifest.csv")
    parser.add_argument("--output_dir", default="outputs/ebloasci_runs/run_001")
    parser.add_argument("--forecast_path", default="")
    parser.add_argument("--skip_ebloasci_bridge", action="store_true")
    parser.add_argument("--mode", default="offline")
    parser.add_argument("--allow_network", default="false")
    parser.add_argument("--num_slices", type=int, default=int(os.getenv("EBLOASCI_PUBLIC_HEALTH_NUM_SLICES", "3")))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    task = task_from_config(args.task_config)
    allow_network = args.allow_network.lower() in {"1", "true", "yes", "on"}
    collector = CollectorAgent(args.collector_config, mode=args.mode, allow_network=allow_network)
    collector_report = collector.run(args.manifest, str(output_dir))
    print(f"Collector loaded {collector_report['loaded_sources']} evidence records")

    if args.forecast_path:
        _run_single_pipeline(args, task, output_dir, collector_report)
        return

    if args.num_slices <= 1:
        _run_single_pipeline(args, task, output_dir, collector_report)
        return

    _run_multi_slice_pipeline(args, task, output_dir, collector_report, args.num_slices)


if __name__ == "__main__":
    main()
