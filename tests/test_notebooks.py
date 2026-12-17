"""Notebooks stay thin front ends: they only call commands that exist, and they carry no saved output."""

import json
import re

from sat_change.__main__ import COMMANDS
from sat_change.paths import ROOT

NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def test_there_is_a_notebook():
    assert NOTEBOOKS


def test_notebooks_call_only_real_commands_and_hold_no_output():
    for path in NOTEBOOKS:
        notebook = json.loads(path.read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert not cell.get("outputs"), f"{path.name} has saved output"
            for command in re.findall(r"python -m sat_change (\S+)", "".join(cell["source"])):
                assert command in COMMANDS, f"{path.name} calls unknown command {command!r}"
