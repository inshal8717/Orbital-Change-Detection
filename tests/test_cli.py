"""The single command line: every command's module must import, and dispatch must reach it."""

import importlib
import subprocess

import pytest

from sat_change import __main__ as cli


def test_every_command_module_imports():
    for name, (module, _) in cli.COMMANDS.items():
        try:
            imported = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] in {"matplotlib", "rasterio", "pystac_client", "planetary_computer"}:
                pytest.skip(f"optional dependency missing for {name}: {exc.name}")
            raise
        assert callable(getattr(imported, "main", None)), f"{module} has no main()"


def test_help_lists_every_command(capsys):
    cli.main([])
    out = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in out


def test_unknown_command_exits_with_the_list():
    with pytest.raises(SystemExit) as exc:
        cli.main(["no-such-command"])
    assert "unknown command" in str(exc.value)


def test_dispatch_passes_remaining_arguments_to_the_module(monkeypatch):
    calls = []
    fake = type("M", (), {"main": staticmethod(lambda argv: calls.append(argv))})
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: fake)
    cli.main(["tables", "--check"])
    assert calls == [["--check"]]


def test_dashboard_starts_streamlit_on_the_dashboard_file(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    cli.main(["dashboard", "--server.port", "8600"])
    assert seen["cmd"][1:4] == ["-m", "streamlit", "run"]
    assert seen["cmd"][4].endswith("dashboard.py")
    assert seen["cmd"][-2:] == ["--server.port", "8600"]
