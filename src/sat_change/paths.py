"""Repository paths shared by the tools in this package.

``ROOT`` is the repository root (the folder that holds ``docs/``, ``configs/`` and ``data/``). It is found
from this file's location, so it is correct for an editable install (``pip install -e .``), which is how the
commands are meant to be run.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"            # downloaded or generated inputs; not tracked by git
OUTPUTS = ROOT / "outputs"      # checkpoints and run logs; not tracked by git
DOCS = ROOT / "docs"
RESEARCH = DOCS / "research"
DATA_DOCS = DOCS / "data"       # result files the README tables are generated from
CONFIGS = ROOT / "configs"
