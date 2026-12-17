"""Command-line entry point: ``python -m sat_change <command> [options]``.

Run ``python -m sat_change`` with no arguments to list the commands, and ``python -m sat_change <command> --help``
for a command's options.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

from sat_change.paths import ROOT

# command name -> (module, what it does)
COMMANDS: dict[str, tuple[str, str]] = {
    "synthetic": ("sat_change.data.synthetic", "generate synthetic before/after scenes with masks"),
    "fetch-oscd": ("sat_change.data.oscd", "download the OSCD benchmark and write its scene split"),
    "fetch-sentinel2": ("sat_change.data.sentinel2", "download Sentinel-2 before/after imagery for one site"),
    "train": ("sat_change.training.pretrain", "self-supervised pretraining on unlabelled image pairs"),
    "predict": ("sat_change.predict", "score one before/after pair with a checkpoint"),
    "evaluate": ("sat_change.evaluation.single", "score a folder of scenes against their masks"),
    "fit-head": ("sat_change.training.fit_head", "fit the change head on the frozen SSL4EO-S12 encoder (cross-validated)"),
    "eval-head": ("sat_change.evaluation.foundation", "score the heads and baselines under one threshold rule (dev or the single test pass)"),
    "export-head": ("sat_change.release", "package a fitted head with its threshold and credits for release"),
    "experiment-train": ("sat_change.training.experiment", "train one configuration with one seed"),
    "experiment-eval": ("sat_change.evaluation.experiment", "evaluate configurations across seeds"),
    "reproduce": ("sat_change.reproduce", "reproduce the held-out synthetic results"),
    "demo": ("sat_change.demo", "quick end-to-end smoke test (not an accuracy measure)"),
    "case-studies": ("sat_change.case_studies", "run the UAE case studies"),
    "example-images": ("sat_change.example_images", "render the example images used in the README"),
    "figures": ("sat_change.evaluation.figures", "render result figures from the saved results"),
    "tables": ("sat_change.evaluation.tables", "regenerate the result tables in the documents"),
    "summary": ("sat_change.evaluation.summary", "summarise the experiment log"),
    "dashboard": ("sat_change.dashboard", "start the Streamlit dashboard in your browser"),
}


def list_commands() -> str:
    width = max(len(name) for name in COMMANDS)
    lines = ["usage: python -m sat_change <command> [options]", "", "commands:"]
    lines += [f"  {name:<{width}}  {text}" for name, (_, text) in COMMANDS.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(list_commands())
        return
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        sys.exit(f"unknown command {name!r}\n\n{list_commands()}")
    if name == "dashboard":
        app = Path(__file__).with_name("dashboard.py")
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), *rest], check=True, cwd=ROOT)
        return
    importlib.import_module(COMMANDS[name][0]).main(rest)


if __name__ == "__main__":
    main()
