# EbloaSci

EbloaSci is my dedicated Ebola virus disease forecasting chain. The project is no longer a generic time-series demo: the main path is data curation, evidence collection, context extraction, text-signal generation, epidemiological feature engineering, model strategy selection, deterministic forecasting, self-correction, risk calibration, evidence review, and medical-style reporting.

Numeric future case forecasts are produced by deterministic forecasting backends. Qwen or another local LLM may support evidence interpretation, text-derived signal extraction, model strategy selection, and report wording, but it must not directly invent future case counts.

## Current Dataset Versions

```text
data/tasks/public_health/datasets/ebloa/
  00_historical_reference/      historical reference data
  01_initial_case/              initial bundled case dataset
  02_update_to_2026_05_25/      first uploaded update and correction trail
  03_update_to_2026_05_27/      latest model-ready update; default run target
```

Placeholder datasets and Python cache files are intentionally removed.

## Main Run

Install the core dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On the offline server, activate the existing Qwen environment instead:

```bash
cd /root/offline/EbloaSci
source /root/qwen-env/bin/activate
bash run_ebloa_agent.sh
```

The default target is `03_update_to_2026_05_27`.

Explicit version runs:

```bash
bash run_ebloa_agent.sh history
bash run_ebloa_agent.sh initial
bash run_ebloa_agent.sh second
bash run_ebloa_agent.sh latest
```

Or pass a dataset directory directly:

```bash
bash run_ebloa_agent.sh \
  data/tasks/public_health/datasets/ebloa/03_update_to_2026_05_27 \
  outputs/ebloasci_runs/03_update_to_2026_05_27
```

## Generated Outputs

```text
outputs/ebloasci_runs/
  RUN_HISTORY.md
```

Run artifacts are not committed to the repository. After execution, each run directory contains:

- `point_forecast.csv`: daily point forecast with cumulative forecast columns.
- `daily_and_cumulative_forecast.png`: daily and cumulative forecast figure.
- `ebloasci_model_forecasts.csv`: per-model forecast table when baseline ensembles are used.
- `ebloasci_forecast_report.json`: model list, weights, metrics, and forecast paths.
- `forecast_backend_report.json`: selected backend and fallback reason.
- `model_strategy_report.json`: model-routing strategy.
- `self_correction_report.json`: previous or retrospective forecast versus newly observed data.
- `self_correction_params.json`: deterministic correction parameters used by the current forecast.
- `data_quality_flags.csv`: suspicious observations retained for audit.
- `text_signal_table.csv`: text-derived outbreak signals converted to model-ready covariates.
- `epi_features.csv`: epidemiological model feature table.
- `medical_forecast_report.md`: medical research report.
- `ebloasci_experiment_visual_report.pdf`: figure-based EbloaSci report.

## Agent Chain

- `CaseCuratorAgent`: converts messy local Word/PDF/text/CSV/JSON/HTML files into a standard daily case table.
- `CollectorAgent`: loads local evidence and manifest records in offline mode.
- `EpiContextAgent`: converts evidence into task context cards.
- `TextSignalAgent`: converts local evidence text into numeric outbreak covariates.
- `EpiFeatureAgent`: builds lag, rolling, intervention, mobility, and text-signal features.
- `ModelStrategyAgent`: chooses model families based on data size, quality, and context.
- `SelfCorrectionAgent`: compares previous or retrospective forecasts with newly uploaded observations and emits deterministic correction parameters.
- `PublicHealthForecastAgent`: routes to the EbloaSci forecasting backend.
- `EbloaSciDiagnosticsAgent`: generates diagnostic figures.
- `CalibrationRiskAgent`: computes risk tables, cumulative forecasts, and threshold summaries.
- `EvidenceReviewerAgent`: checks forecast consistency with evidence and constraints.
- `MedicalReportAgent`: writes the final medical research report.

## Curating New Messy Data

Use this only when the source is not already a clean model-ready CSV.

```bash
bash run_case_curator.sh \
  /root/offline/raw_ebloa_docs_updated \
  data/tasks/public_health/datasets/ebloa/04_next_update \
  bdbv_next_update \
  "DRC + Uganda aggregate"
```

Then run:

```bash
bash run_ebloa_agent.sh \
  data/tasks/public_health/datasets/ebloa/04_next_update \
  outputs/ebloasci_runs/04_next_update
```

If the update package already contains a model-ready CSV, install it as `data.csv`, copy the append file as `append_recent_updates.csv`, write `task_config.yaml` and `sources_manifest.csv`, then run the agent directly.

## Self-Correction

EbloaSci self-correction runs before forecasting. If a previous `point_forecast.csv` exists in the same output directory, it is compared with newly observed dates. If there is no usable previous forecast overlap, EbloaSci detects the new-data start date from files such as `append_recent_updates.csv`, `*_update_append*.csv`, `case_curator_raw_records.jsonl`, or `sources_manifest.csv`, then creates a retrospective old-data forecast and scores it against the newly uploaded observations.

Suspicious single-day spikes are retained in `forecast_revision_table.csv`, written to `data_quality_flags.csv`, and excluded from bias/scale estimation when they look like cumulative-count or parsing errors.

## Research Use

EbloaSci is for research support only. It is not a substitute for clinical judgment, official surveillance, clinical triage, outbreak response, or public-health decision-making.
