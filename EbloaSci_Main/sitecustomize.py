"""
Project-level runtime bridge for server dependency layout.

When running from the project root, Python imports this before user code.
It appends baichuan-env site-packages after qwen-env packages so qwen keeps
priority for torch/transformers while baichuan supplies missing EbloaSci deps.
"""

from __future__ import annotations

import os
import sys


def _append_existing(path: str) -> None:
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.append(path)


extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", "/root/baichuan-env/lib/python3.13/site-packages")
for raw_path in extra_paths.split(os.pathsep):
    _append_existing(raw_path.strip())
