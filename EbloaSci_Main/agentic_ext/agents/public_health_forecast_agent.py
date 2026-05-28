from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from agentic_ext.agents.ebloasci_forecast_agent import EbloaSciPublicHealthForecastAgent
from agentic_ext.tools.evidence_schema import write_json

logger = logging.getLogger(__name__)


class PublicHealthForecastAgent:
    """Route all numeric forecasting through the EbloaSci forecasting core."""

    def __init__(self, task_config: str):
        self.task_config = task_config

    def run(
        self,
        output_dir: str,
        series_override: dict[str, Any] | None = None,
        test_series_override: dict[str, Any] | None = None,
        slice_metadata: dict[str, Any] | None = None,
        strategy_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        agent = EbloaSciPublicHealthForecastAgent(self.task_config)
        report = agent.run(
            output_dir=output_dir,
            series_override=series_override,
            test_series_override=test_series_override,
            slice_metadata=slice_metadata,
            strategy_override=strategy_override,
        )
        report["forecast_backend"] = "ebloasci"
        report["forecast_backend_reason"] = "EbloaSci is the only active forecasting backend in this package."

        write_json(
            output_path / "forecast_backend_report.json",
            {
                "backend": "ebloasci",
                "reason": report["forecast_backend_reason"],
                "selected_models": report.get("selected_models", []),
            },
        )
        write_json(output_path / "ebloasci_forecast_report.json", report)
        return report
