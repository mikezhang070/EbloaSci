from __future__ import annotations

from pathlib import Path
from typing import Any


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    target = Path(path)
    if not target.exists():
        return {}
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    return payload or {}


def task_from_config(path: str | Path) -> dict[str, Any]:
    config = load_yaml(path)
    return config.get("task", config)
