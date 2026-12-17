"""Fill the result tables in the v2 documents from the result files.

Markdown files hold blocks like::

    <!-- v2:test_main file=v2_results.json -->
    (generated table)
    <!-- /v2 -->

This script regenerates every block from ``docs/data/<file>``, so no metric in
a table is typed by hand. ``--check`` exits with an error when a block is out
of date, which tests/test_docs.py uses.

Usage:
    python -m sat_change tables                # rewrite the blocks
    python -m sat_change tables --check        # verify only
"""

from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np

from sat_change.paths import ROOT

DOCUMENTS = ["README.md", "docs/research/V2_RESULTS.md", "docs/research/CASE_STUDIES.md", "docs/research/V2_EXPERIMENTS.md",
             "docs/research/V2_IMPROVEMENT_SUMMARY.md",
             "docs/research/FOUNDATION_RESULTS.md"]
BLOCK = re.compile(r"(<!-- v2:(\w+)((?: \w+=[^ ]+)*) -->\n)(.*?)(<!-- /v2 -->)", re.S)
LABELS = {
    "diff_shared": "Colour difference, shared stretch",
    "diff_raw": "Colour difference, raw values",
    "trained": "Trained network",
    "untrained": "Same network, untrained (random weights)",
}
ORDER = ["trained", "untrained", "diff_shared", "diff_raw"]
SYNTHETIC_LABELS = {
    "trained": "Trained network (shared stretch, current)",
    "trained_per_photo": "Same trained network, old per-photo stretch",
    "untrained": "Same network, untrained (random weights)",
    "diff_shared": "Colour difference, shared stretch",
    "diff_per_photo": "Colour difference, per-photo stretch",
    "diff_raw": "Colour difference, raw values",
}
SYNTHETIC_ORDER = list(SYNTHETIC_LABELS)


def load(name: str) -> dict:
    return json.loads((ROOT / "docs" / "data" / name).read_text())


def cell(stat: dict, digits: int = 3) -> str:
    if stat["n"] > 1:
        return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"
    return f"{stat['mean']:.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def metric_table(headline: dict, rule: str, scope: str) -> str:
    rows = []
    for method in ORDER:
        if method not in headline:
            continue
        h = headline[method]
        rows.append([LABELS[method], cell(h[f"auroc_{scope}"]), cell(h[f"ap_{scope}"])]
                    + [cell(h[f"{rule}_{scope}_{m}"]) for m in ("f1", "iou", "precision", "recall")])
    return table(["Method", "AUROC", "PR-AUC", "F1", "IoU", "Precision", "Recall"], rows)


def test_main(data: dict, **_) -> str:
    return metric_table(data["test"]["headline"], "val_threshold", "pooled")


def test_combined(data: dict, base: str, **_) -> str:
    """The v1 network (from the ``base`` result file) beside the improved one and the references."""
    rows = []
    sources = [("v1 network, as originally built", load(base)["test"]["headline"]["trained"]),
               ("Improved network (after the loop)", data["test"]["headline"]["trained"]),
               ("Improved scoring, untrained network", data["test"]["headline"]["untrained"]),
               (LABELS["diff_shared"], data["test"]["headline"]["diff_shared"]),
               (LABELS["diff_raw"], data["test"]["headline"]["diff_raw"])]
    for label, h in sources:
        rows.append([label, cell(h["auroc_pooled"]), cell(h["ap_pooled"])]
                    + [cell(h[f"val_threshold_pooled_{m}"]) for m in ("f1", "iou", "precision", "recall")])
    return table(["Method", "AUROC", "PR-AUC", "F1", "IoU", "Precision", "Recall"], rows)


def test_otsu(data: dict, **_) -> str:
    return metric_table(data["test"]["headline"], "otsu", "pooled")


def test_scene_mean(data: dict, **_) -> str:
    return metric_table(data["test"]["headline"], "val_threshold", "mean")


def val_main(data: dict, **_) -> str:
    return metric_table(data["val"]["headline"], "loso", "pooled")


def val_thresholds(data: dict, **_) -> str:
    rows = []
    for method in ORDER:
        for label, result in sorted(data["val"]["methods"].get(method, {}).items()):
            name = LABELS[method] + ("" if label == "-" else f" ({label.replace('seed', 'seed ')})")
            rows.append([name, f"{result['threshold']:.4g}", f"{result['in_sample']['pooled']['f1']:.3f}",
                         f"{result['loso']['pooled']['f1']:.3f}", f"{result['otsu']['pooled']['f1']:.3f}"])
    return table(["Method", "Threshold fitted on validation", "Validation F1 at that threshold",
                  "Validation F1, leave one scene out", "Validation F1, per-scene Otsu"], rows)


def paired(data: dict, split: str = "test", **_) -> str:
    block = data[split]["paired_val_threshold" if split == "test" else "paired_loso"]
    names = {"vs_diff_shared": "colour difference (shared stretch)", "vs_untrained": "untrained network (same seed)"}
    rows = []
    for seed, comparisons in sorted(block.items()):
        for key, c in comparisons.items():
            lo, hi = c["pooled_f1_diff_ci95"]
            rows.append([f"Trained ({seed.replace('seed', 'seed ')}) minus {names[key]}", f"{c['pooled_f1_diff']:+.3f}",
                         f"{lo:+.3f} to {hi:+.3f}", f"{c['mean_scene_f1_diff']:+.3f} ± {c['std_scene_f1_diff']:.3f}",
                         f"{c['scenes_won']} of {c['scenes']}"])
    return table(["Comparison", "Pooled F1 difference", "95% interval (scenes resampled)",
                  "Per-scene F1 difference, mean ± spread", "Scenes the trained network wins"], rows)


def per_scene(data: dict, split: str = "test", seed: str = "seed42", **_) -> str:
    block = data[split]
    rule = "val_threshold" if split == "test" else "loso"
    rows = []
    for i, scene in enumerate(block["scenes"]):
        row = [scene]
        for method in ORDER:
            variants = block["methods"].get(method)
            if not variants:
                continue
            result = variants["-"] if "-" in variants else variants[seed]
            row += [f"{result[rule]['per_scene'][i]['f1']:.3f}", f"{result['ranking']['per_scene'][i]['auroc']:.3f}"]
        rows.append(row)
    header = ["Scene"]
    short = {"trained": "Trained", "untrained": "Untrained", "diff_shared": "Diff shared", "diff_raw": "Diff raw"}
    for method in ORDER:
        if method in block["methods"]:
            header += [f"{short[method]} F1", f"{short[method]} AUROC"]
    return table(header, rows)


def case_studies(data: dict, **_) -> str:
    rows = [[s["name"], f"{s['before_date']} to {s['after_date']}", f"{s['height']} × {s['width']}",
             f"{s['model_marked_fraction']:.1%}", f"{s['diff_marked_fraction']:.1%}", f"{s['agreement_iou']:.2f}"]
            for s in data["sites"]]
    return table(["Site", "Dates of the best acquisition in each window", "Size (pixels)", "Marked by the trained network",
                  "Marked by the colour difference", "Overlap of the two masks (IoU)"], rows)


def case_sites(data: dict, **_) -> str:
    rows = []
    for s in data["sites"]:
        lon, lat = s["center"]
        sources = "; ".join(f"[{src['title']}]({src['url']})" for src in s["sources"])
        rows.append([f"**{s['name']}** (`{s['key']}`)", s["change"], f"{lat:.4f} N, {lon:.4f} E. {s['center_source']}",
                     f"{s['size_km']} km", s["before"].replace("/", " to "), s["after"].replace("/", " to "), sources])
    header = ["Site", "What changed, and when", "Scene centre (`--center` is lon,lat)", "Size", "Before window",
              "After window", "Sources"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def case_fetch(data: dict, **_) -> str:
    out = []
    for s in data["sites"]:
        out.append(f"**{s['name']}**\n\n```bash\n{s['fetch_command']}\n```\n")
        rows = []
        for label in ("before", "after"):
            for a in s["acquisitions"][label]:
                rows.append([label, a["date"], f"`{a['id']}`", f"{a['cloud_cover']:.2f}%", str(a["processing_baseline"]),
                             "yes" if a["boa_offset_removed"] else "no"])
        out.append(table(["Window", "Date", "Sentinel-2 acquisition", "Cloud cover of the tile", "Processing baseline",
                          "1000 offset removed"], rows))
        out.append(f"Output grid: {s['height']} × {s['width']} pixels at 10 m, both dates on the same grid.\n")
    return "\n".join(out)


def experiments(data: dict, **_) -> str:
    rows = []
    for e in data["experiments"]:
        rows.append([e["id"], e["change"], e["kind"], e["seeds"], e["primary"], e["delta"], e["ap"], e["decision"]])
    return table(["#", "Single change", "Kind", "Seeds", "Validation F1 (leave one scene out)", "Change vs best so far",
                  "Validation PR-AUC", "Decision"], rows)


FOUNDATION_LABELS = {
    "diff_raw": "Colour difference, raw values (the bar)",
    "diff_shared": "Colour difference, shared stretch",
    "head_pretrained": "Frozen SSL4EO-S12 encoder + head",
    "head_random": "Same architecture, random encoder weights",
}
FOUNDATION_KEY = {"dev": "loso", "test": "fixed"}


def _mean_std(values: list[float]) -> str:
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def foundation_table(data: dict, split: str = "dev", **_) -> str:
    """One row per method; learned methods show mean ± std over seeds. The oracle column is an upper bound."""
    section = data.get(split)
    if section is None:
        return "Not run yet.\n"
    key, rows = FOUNDATION_KEY[split], []
    for method, label in FOUNDATION_LABELS.items():
        runs = list(section["methods"].get(method, {}).values())
        if not runs:
            continue
        rows.append([label,
                     _mean_std([r[key]["pooled"]["f1"] for r in runs]),
                     _mean_std([r[key]["mean"]["f1"] for r in runs]),
                     _mean_std([r["ranking"]["pooled"]["auroc"] for r in runs]),
                     _mean_std([r["ranking"]["pooled"]["ap"] for r in runs]),
                     _mean_std([r["oracle"]["f1"] for r in runs])])
    return table(["Method", "Pooled F1", "Mean scene F1", "AUROC", "PR-AUC", "Oracle F1 (upper bound)"], rows)


def foundation_compare(data: dict, split: str = "dev", **_) -> str:
    """Pooled-F1 difference (first minus second) with its scene-resampled 95% interval, per seed, and the verdict."""
    section = data.get(split)
    if section is None:
        return "Not run yet.\n"
    rows = []
    for name, entry in section["comparisons"].items():
        cells = [f"{seed}: {c['pooled_f1_diff']:+.3f} [{c['pooled_f1_diff_ci95'][0]:+.3f}, {c['pooled_f1_diff_ci95'][1]:+.3f}]"
                 for seed, c in entry["per_seed"].items()]
        rows.append([name, "<br>".join(cells), entry["verdict"] or "n/a"])
    return table(["Comparison", "Pooled F1 difference [95% interval]", "Verdict"], rows)


def synthetic(data: dict, **_) -> str:
    """Held-out synthetic scenes (pipeline check only): one row per method, written by ``reproduce``."""
    rows = []
    for method in SYNTHETIC_ORDER:
        if method not in data:
            continue
        m = data[method]
        rows.append([SYNTHETIC_LABELS[method], f"{m['auroc']:.3f}", f"{m['f1']:.3f}", f"{m['iou']:.3f}",
                     f"{m['precision']:.3f}", f"{m['recall']:.3f}"])
    return table(["Method", "AUROC", "F1", "IoU", "Precision", "Recall"], rows)


RENDERERS = {f.__name__: f for f in (test_main, test_combined, test_otsu, test_scene_mean, val_main, val_thresholds, paired,
                                     per_scene, case_studies, case_sites, case_fetch, experiments, synthetic,
                                     foundation_table, foundation_compare)}


def render(text: str) -> str:
    def replace(match: re.Match) -> str:
        options = dict(pair.split("=") for pair in match.group(3).split())
        data = load(options.pop("file"))
        return match.group(1) + RENDERERS[match.group(2)](data, **options) + match.group(5)

    return BLOCK.sub(replace, text)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    stale = []
    for name in DOCUMENTS:
        path = ROOT / name
        if not path.exists():
            continue
        text = path.read_text()
        rendered = render(text)
        if rendered != text:
            stale.append(name)
            if not args.check:
                path.write_text(rendered)
                print(f"updated {name}")
    if args.check and stale:
        sys.exit(f"out-of-date result tables in: {', '.join(stale)}. Run python -m sat_change tables")
    if not stale:
        print("all result tables are up to date")


if __name__ == "__main__":
    main()
