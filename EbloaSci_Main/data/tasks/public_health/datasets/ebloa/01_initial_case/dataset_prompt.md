# EbloaSci Current Outbreak Dataset Prompt

This dataset represents a compact Ebola virus disease outbreak surveillance table for research-method testing. The target is `new_cases`, an incident case count that must remain non-negative.

Context columns describe public-health risk and response proxies: contact tracing, safe burial or funeral exposure, healthcare strain, mobility, cross-border movement, intervention intensity, deaths, active cases, and reporting notes. These covariates are intended for forecasting context, not causal claims.

The model should forecast future incident cases using explicit forecasting backends. LLM outputs may support interpretation, signal extraction, and strategy selection, but they must not directly generate numeric forecasts.
