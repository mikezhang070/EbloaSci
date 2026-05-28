from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from agentic_ext.agents.self_correction_agent import SelfCorrectionAgent


class EbloaAgent:
    """EbloaSci wrapper around the ebola virus disease forecasting pipeline."""

    DEFAULT_DATASET = "data/tasks/public_health/datasets/ebloa/03_update_to_2026_05_27"

    def __init__(
        self,
        dataset_dir: str = DEFAULT_DATASET,
        output_dir: str | None = None,
        num_slices: int | None = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir) if output_dir else Path("outputs/ebloasci_runs") / self.dataset_dir.name
        self.num_slices = num_slices

    def run(self) -> dict[str, Any]:
        task_config = self.dataset_dir / "task_config.yaml"
        manifest = self.dataset_dir / "sources_manifest.csv"
        if not task_config.exists():
            raise FileNotFoundError(f"EbloaSci task config not found: {task_config}")
        if not manifest.exists():
            raise FileNotFoundError(f"EbloaSci manifest not found: {manifest}")

        correction_report = SelfCorrectionAgent(str(task_config)).run(str(self.output_dir))

        env = os.environ.copy()
        env.setdefault("EBLOASCI_DISEASE_PROFILE", "ebloa")
        env.setdefault("EBLOASCI_QWEN_TEXT_SIGNAL", "true")
        env.setdefault("EBLOASCI_QWEN_MODEL_STRATEGY", "true")
        env.setdefault("EBLOASCI_PUBLIC_HEALTH_FORECAST_BACKEND", "auto")

        cmd = [
            sys.executable,
            "-m",
            "agentic_ext.run_public_health_pipeline",
            "--task_config",
            str(task_config),
            "--collector_config",
            "agentic_ext/configs/collector.yaml",
            "--manifest",
            str(manifest),
            "--output_dir",
            str(self.output_dir),
            "--mode",
            "offline",
        ]
        if self.num_slices is not None:
            cmd.extend(["--num_slices", str(self.num_slices)])

        completed = subprocess.run(cmd, check=True, env=env)
        return {
            "agent_name": "EbloaSci",
            "dataset_dir": str(self.dataset_dir),
            "output_dir": str(self.output_dir),
            "self_correction": correction_report,
            "returncode": completed.returncode,
        }
