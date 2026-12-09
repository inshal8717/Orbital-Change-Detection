"""Repository paths shared by the tools in this package.

``ROOT`` is the repository root (the folder that holds ``docs/``, ``configs/`` and ``data/``). It is found
from this file's location, so it is correct for an editable install (``pip install -e .``), which is how the
scripts are meant to be run.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
RESEARCH = DOCS / "research"
DATA_DOCS = DOCS / "data"
CONFIGS = ROOT / "configs"
