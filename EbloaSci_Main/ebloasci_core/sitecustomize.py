"""
Runtime path bridge for the server layout.

The qwen environment must keep priority for torch/transformers/tokenizers.
The baichuan environment is appended only to provide missing EbloaSci dependencies
such as langgraph.
"""

from __future__ import annotations

import os
import sys


def _append_path(path: str) -> None:
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.append(path)


default_baichuan_site = "/root/baichuan-env/lib/python3.13/site-packages"
extra_paths = os.getenv("EBLOASCI_EXTRA_SITE_PACKAGES", default_baichuan_site)

for raw_path in extra_paths.split(os.pathsep):
    _append_path(raw_path.strip())
