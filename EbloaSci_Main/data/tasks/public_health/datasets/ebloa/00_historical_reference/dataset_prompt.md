# EbloaSci Historical Surveillance Dataset Prompt

This dataset is a compact historical Ebola virus disease surveillance example for testing EbloaSci over a longer but lower-frequency window. The target is `new_cases`, and all forecasts must remain non-negative.

Because the series is sparse and low-count, MAE and count-aware metrics should be emphasized over raw MAPE. Context covariates describe intervention timing, contact tracing, funeral exposure, healthcare strain, and mobility proxies.
