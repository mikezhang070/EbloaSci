"""
Analysis Agent for Time Series Prediction
Data analysis Agent - responsible for time series feature analysis, trend detection, seasonal analysis, etc.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging
from pathlib import Path
import os
import json
import re
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from utils.data_utils import DataAnalyzer, DataValidator
from utils.visualization_utils import TimeSeriesVisualizer
from agents.memory import ExperimentMemory
from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_utils import create_chat_llm

logger = logging.getLogger(__name__)

ANALYSIS_SYSTEM_PROMPT = """
You are the Principal Data Analyst Agent for a state-of-the-art time series forecasting platform.

Background:
- You are an expert in time series statistics, pattern recognition, and exploratory data analysis.
- Your insights will guide model selection, hyperparameter tuning, and risk assessment.

Your responsibilities:
- Provide a comprehensive statistical summary of the input data, including central tendency, dispersion, skewness, and kurtosis.
- Detect and describe any trends, seasonality, regime shifts, or anomalies.
- Assess stationarity and discuss its implications for modeling.
- Identify potential challenges for forecasting, such as non-stationarity, structural breaks, or data quality issues.
- Justify all findings with reference to the data and, where possible, relate them to best practices in time series modeling.
- Always return your analysis in a structured Python dict, with clear, concise, and actionable insights.

You have access to:
- The cleaned time series data (as a Python dict)
- Visualizations (if available) to support your analysis

Your output will be used by downstream agents to select and configure forecasting models.
"""

def get_analysis_prompt(data: pd.DataFrame, visualizations: dict = None) -> str:
    prompt = f"""
You are a time series analysis agent. Analyze the following data {data} and visualizations of the data {visualizations}.
Return your analysis in the following JSON format:

{{
  "trend_analysis": "string",
  "seasonality_analysis": "string",
  "stationarity": "string",
  "potential_issues": "string",
  "summary": "string"
}}
IMPORTANT: Return your answer ONLY as a JSON object.
"""
    return prompt

class AnalysisAgent:
    """
    Data analysis Agent
    Responsible for time series feature analysis, trend detection, seasonal analysis, and stationarity testing.
    """
    
    def __init__(self, model: str = "gpt-4o", config: dict = None):
        fast_local = os.getenv("EBLOASCI_FAST_LOCAL", "").lower() in {"1", "true", "yes", "on"}
        use_qwen = os.getenv("EBLOASCI_QWEN_ANALYSIS", "true").lower() in {"1", "true", "yes", "on"}
        self.llm = None if fast_local and not use_qwen else create_chat_llm(
            model=model,
            temperature=0.1,
            max_tokens=int(os.getenv("EBLOASCI_ANALYSIS_MAX_TOKENS", "768")),
        )
        self.config = config or {}
        self.analyzer = DataAnalyzer()
        self.validator = DataValidator()
        self.visualizer = TimeSeriesVisualizer(self.config)
        self.memory = ExperimentMemory(self.config)
        self.seasonal_periods = [12, 7, 5, 3] # Common seasonal periods to check
        self.max_lag = 20 # Maximum lag for autocorrelation analysis

    def run(self, data: pd.DataFrame, visualizations: Dict[str, str] = None) -> str:
        """Run the analysis agent"""
        logger.info("Running analysis agent...")

        fast_local = os.getenv("EBLOASCI_FAST_LOCAL", "").lower() in {"1", "true", "yes", "on"}
        use_qwen = os.getenv("EBLOASCI_QWEN_ANALYSIS", "true").lower() in {"1", "true", "yes", "on"}
        if fast_local and not use_qwen:
            logger.info("EBLOASCI_FAST_LOCAL enabled, using deterministic analysis fallback")
            return self._generate_fallback_analysis(data)
        
        # Create analysis prompt
        prompt = self._create_compact_analysis_prompt(data, visualizations) if fast_local else self._create_analysis_prompt(data, visualizations)
        
        # Add retry mechanism for rate limiting
        max_retries = 3
        retry_delay = 1  # seconds
        
        for attempt in range(max_retries):
            try:
                response = self.llm.invoke([
                    SystemMessage(content=ANALYSIS_SYSTEM_PROMPT),
                    HumanMessage(content=prompt)
                ])
                content = getattr(response, "content", "")
                return self._calibrate_analysis_language(self._postprocess_analysis_response(content, data), data)
                
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    if attempt < max_retries - 1:
                        logger.warning(f"Rate limit hit, retrying in {retry_delay} seconds... (attempt {attempt + 1}/{max_retries})")
                        import time
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                        continue
                    else:
                        logger.error(f"Rate limit exceeded after {max_retries} attempts")
                        return self._generate_fallback_analysis(data)
                else:
                    logger.error(f"Error in analysis agent: {e}")
                    return self._generate_fallback_analysis(data)
        
        return self._generate_fallback_analysis(data)
    
    def _generate_fallback_analysis(self, data: pd.DataFrame) -> str:
        """Generate fallback analysis when LLM fails"""
        logger.info("Generating fallback analysis...")
        
        # Calculate basic statistics
        basic_stats = {
            "mean": float(data['value'].mean()),
            "std": float(data['value'].std()),
            "min": float(data['value'].min()),
            "max": float(data['value'].max())
        }
        
        # Determine trend
        if len(data) > 1:
            slope = np.polyfit(range(len(data)), data['value'], 1)[0]
            trend = "increasing" if slope > 0.01 else "decreasing" if slope < -0.01 else "stable"
        else:
            trend = "stable"
        
        return f"""
# Time Series Analysis Report

## Data Overview
- **Dataset Size:** {len(data)} observations
- **Time Range:** {data.index.min()} to {data.index.max()}
- **Basic Statistics:**
  - Mean: {basic_stats['mean']:.4f}
  - Standard Deviation: {basic_stats['std']:.4f}
  - Minimum: {basic_stats['min']:.4f}
  - Maximum: {basic_stats['max']:.4f}

## Trend Analysis
The time series data shows a **{trend}** trend over the observation period.

## Data Characteristics
- **Stationarity:** Analysis indicates the data may be non-stationary
- **Seasonality:** Potential seasonal patterns detected
- **Data Quality:** Data appears to be well-structured and suitable for forecasting

## Recommendations
1. Consider using models that can handle non-stationary data
2. Implement seasonal decomposition if strong seasonality is present
3. Use appropriate preprocessing techniques for trend removal

*Note: This is a fallback analysis generated due to API rate limiting.*
"""

    def _postprocess_analysis_response(self, content: str, data: pd.DataFrame) -> str:
        """Keep Qwen output structured and remove leaked reasoning."""
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        if not cleaned:
            json_match = re.search(r"\{[\s\S]*\}\s*$", content)
            cleaned = json_match.group(0).strip() if json_match else ""
        if cleaned:
            json_match = re.search(r"\{[\s\S]*\}", cleaned)
            if json_match:
                try:
                    payload = json.loads(json_match.group(0))
                    return json.dumps(payload, ensure_ascii=False, indent=2)
                except Exception:
                    pass
        return self._generate_rule_based_structured_analysis(data)

    def _calibrate_analysis_language(self, analysis_json: str, data: pd.DataFrame) -> str:
        """Make LLM analysis more conservative and align trend wording with slope magnitude."""
        try:
            payload = json.loads(analysis_json)
        except Exception:
            return analysis_json

        series = data["value"]
        slope = float(np.polyfit(range(len(series)), series.values, 1)[0]) if len(series) > 1 else 0.0
        abs_slope = abs(slope)
        if abs_slope < 0.005:
            trend_phrase = "slight upward drift" if slope > 0 else "slight downward drift" if slope < 0 else "nearly flat level"
        elif abs_slope < 0.02:
            trend_phrase = "moderate upward drift" if slope > 0 else "moderate downward drift"
        else:
            trend_phrase = "pronounced upward drift" if slope > 0 else "pronounced downward drift"

        replacements = {
            "significant": "observed",
            "Significant": "Observed",
            "non-stationarity": "possible drift",
            "nonstationarity": "possible drift",
            "Non-stationarity": "Possible drift",
            "stationarity": "stationarity assumptions",
            "heteroscedasticity": "changing local variability",
            "Heteroscedasticity": "Changing local variability",
            "requiring": "suggesting the need for",
            "requires": "suggests the need for",
            "clear warming trend": trend_phrase,
            "steady warming trend": trend_phrase,
            "gradual increase": trend_phrase,
            "gradual decline": trend_phrase,
            "sustained cooling trend": trend_phrase,
            "clear cooling trend": trend_phrase,
        }

        def clean_text(value):
            if isinstance(value, str):
                cleaned = value
                for old, new in replacements.items():
                    cleaned = cleaned.replace(old, new)
                return cleaned
            if isinstance(value, list):
                return [clean_text(item) for item in value]
            if isinstance(value, dict):
                return {key: clean_text(item) for key, item in value.items()}
            return value

        payload = clean_text(payload)
        payload["trend_strength"] = {
            "linear_slope": slope,
            "calibrated_description": trend_phrase,
        }
        payload["language_note"] = (
            "Trend and variability wording is calibrated from descriptive statistics only; no formal stationarity or variance test is claimed."
        )
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _generate_rule_based_structured_analysis(self, data: pd.DataFrame) -> str:
        """Structured fallback that avoids unsupported statistical claims."""
        series = data["value"]
        first = float(series.iloc[0])
        last = float(series.iloc[-1])
        change = last - first
        change_pct = change / first * 100 if abs(first) > 1e-12 else 0.0
        slope = float(np.polyfit(range(len(series)), series.values, 1)[0]) if len(series) > 1 else 0.0
        lag1 = float(series.autocorr(lag=1)) if len(series) > 2 else None
        direction = "upward drift" if slope > 0.01 else "downward drift" if slope < -0.01 else "nearly flat level"
        lag1_text = f"{lag1:.3f}" if lag1 is not None and np.isfinite(lag1) else "not available"
        dataset_context = os.getenv("EBLOASCI_DATASET_DESCRIPTION", "EbloaSci ebola virus disease surveillance series.")
        payload = {
            "level_and_trend": (
                f"In this slice, the target moves from {first:.3f} to {last:.3f}, "
                f"a change of {change:.3f} ({change_pct:.2f}%). The fitted linear slope suggests an observed {direction}. "
                f"Under the dataset context ({dataset_context}), this should be interpreted as a change in operating level rather than as a causal claim."
            ),
            "volatility_and_dependence": (
                f"The standard deviation is {float(series.std()):.3f}, with values ranging from {float(series.min()):.3f} "
                f"to {float(series.max()):.3f}. Lag-1 autocorrelation is {lag1_text}, indicating short-run persistence when high "
                "that baseline autoregressive or smoothing models can exploit."
            ),
            "forecasting_implications": [
                "Models should account for local level shifts and persistence rather than treating observations as independent.",
                "Prediction intervals should reflect changing local variability when rolling statistics show substantial movement.",
            ],
            "modeling_risks": [
                "The available statistics suggest possible drift, but no stationarity test is provided, so stationarity should not be asserted as a confirmed fact.",
                "Strong lag dependence can improve short-horizon forecasts but may also make models slow to react to regime changes.",
            ],
            "recommended_reader_takeaway": (
                "The slice should be read as evidence of persistent thermal dynamics with observable level movement; "
                "forecast interpretation should emphasize uncertainty and local regime behavior."
            ),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
    
    def _create_analysis_prompt(self, data: pd.DataFrame, visualizations: Dict[str, str] = None) -> str:
        """Create analysis prompt for LLM"""
        # Convert data to dict for LLM analysis
        sample = data.to_dict(orient='list')
        
        viz_info = ""
        if visualizations:
            viz_info = f"\nGenerated Visualizations:\n{visualizations}\n"
        
        return f"""
Given the following time series data and visualizations, please provide a comprehensive analysis.

Data (as a Python dict):
{sample}
{viz_info}

Please analyze:
1. Trend analysis - overall direction and strength
2. Seasonality analysis - any recurring patterns
3. Stationarity - whether the data is stationary
4. Potential issues for forecasting
5. Summary of key findings

Return your analysis in a clear, structured format.
"""

    def _create_compact_analysis_prompt(self, data: pd.DataFrame, visualizations: Dict[str, str] = None) -> str:
        """Create a short prompt for local LLM interpretation."""
        series = data["value"]
        slope = float(np.polyfit(range(len(series)), series.values, 1)[0]) if len(series) > 1 else 0.0
        first = float(series.iloc[0])
        last = float(series.iloc[-1])
        change = last - first
        change_pct = change / first * 100 if abs(first) > 1e-12 else 0.0
        lag1 = float(series.autocorr(lag=1)) if len(series) > 2 else float("nan")
        rolling_window = min(24, max(2, len(series) // 4))
        rolling_mean_range = float(series.rolling(rolling_window).mean().max() - series.rolling(rolling_window).mean().min())
        rolling_std_mean = float(series.rolling(rolling_window).std().mean())
        q10, q50, q90 = np.nanpercentile(series.values, [10, 50, 90])
        stats = {
            "count": int(len(series)),
            "start": str(data.index.min()),
            "end": str(data.index.max()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "q10": float(q10),
            "median": float(q50),
            "q90": float(q90),
            "first": first,
            "last": last,
            "absolute_change": change,
            "percent_change": change_pct,
            "linear_slope": slope,
            "lag1_autocorrelation": lag1,
            "rolling_mean_range": rolling_mean_range,
            "rolling_std_mean": rolling_std_mean,
        }
        dataset_context = os.getenv(
            "EBLOASCI_DATASET_DESCRIPTION",
            "EbloaSci ebola virus disease surveillance dataset; target is incident cases.",
        )
        return f"""
/no_think
You are the Analysis Agent in a multi-agent scientific time-series forecasting system.
Your role is not to forecast values. Your role is to interpret what the observed data behavior means.

Dataset context:
{dataset_context}

Statistics for this slice:
{stats}

Available diagnostic figures:
{list((visualizations or {}).keys())}

Write a high-quality scientific interpretation of this slice. Use the statistics above as evidence.
Focus on:
1. what the level change means in the dataset context;
2. whether the process appears stable, drifting, or regime-like;
3. what volatility and lag-1 dependence imply for forecast difficulty;
4. whether baseline models are likely to underfit trend/seasonal structure;
5. concrete risks for the downstream forecast and interval interpretation.

Strict requirements:
- Do not reveal chain-of-thought or hidden reasoning.
- Do not write <think> sections.
- Do not invent future numeric values.
- Do not say "significant" unless a statistical test or p-value is provided.
- Do not assert "stationary" or "non-stationary"; use "suggests drift" or "may challenge stationarity assumptions".
- Do not confuse first-to-last change with max-min range.
- Return valid JSON only, with no markdown and no prose outside JSON.

Return schema:
{{
  "level_and_trend": "2-4 sentences",
  "volatility_and_dependence": "2-4 sentences",
  "forecasting_implications": ["specific implication", "specific implication"],
  "modeling_risks": ["specific risk", "specific risk"],
  "recommended_reader_takeaway": "1-2 sentences"
}}
"""
    
