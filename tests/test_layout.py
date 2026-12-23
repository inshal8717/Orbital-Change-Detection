"""The four subpackages keep a one-way dependency order (see docs/research/FOUNDATION_PLAN.md, section 4)."""

import ast

from sat_change.paths import ROOT

PACKAGE = ROOT / "src" / "sat_change"

# Each subpackage may import from itself and from the ones listed here. ``paths`` is shared by everyone.
ALLOWED = {
    "data": {"data"},
    "models": {"models", "data"},
    "training": {"training", "models", "data"},
    "evaluation": {"evaluation", "models", "data"},
}
SHARED = {"paths"}


def _imported_modules(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                yield "." * node.level + (node.module or "")
            elif node.module == "sat_change":
                yield from (f"sat_change.{alias.name}" for alias in node.names)
            elif node.module:
                yield node.module
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)


def test_subpackages_import_only_downward():
    violations = []
    for package, allowed in ALLOWED.items():
        for path in sorted((PACKAGE / package).glob("*.py")):
            for module in _imported_modules(path):
                if module.startswith("."):
                    violations.append(f"{path.name}: relative import {module!r}; use sat_change.<package>.<module>")
                    continue
                parts = module.split(".")
                if parts[0] != "sat_change" or len(parts) < 2:
                    continue
                target = parts[1]
                if target in SHARED or target in allowed:
                    continue
                violations.append(f"{package}/{path.name} imports sat_change.{target}")
    assert not violations, "\n".join(violations)


def test_every_module_belongs_to_a_package_or_the_interface_layer():
    interface = {
        "__init__", "__main__", "paths", "dashboard", "detect", "predict", "demo", "reproduce",
        "case_studies", "example_images", "release", "api",
    }
    stray = sorted(p.stem for p in PACKAGE.glob("*.py") if p.stem not in interface)
    assert not stray, f"modules left in the flat folder: {stray}"
