"""Score the frozen-encoder change heads and the colour-difference baselines under one threshold rule.

Every method is cut with the same rule. On the 14 development scenes, scene ``i`` is cut at the threshold that
maximises pooled F1 on the *other* development scenes (leave one scene out). For a learned head the scores are
out-of-fold, so no scene is ever cut with a threshold fitted on a head that trained on it. For the test pass the
threshold is fitted once on all 14 development scenes and then applied unchanged.

Two phases:

    --split dev    development scenes only; writes the "dev" part of ``foundation_results.json``. Never opens a test file.
    --split test   the single test pass. Refused if the configuration changed since the dev phase, and refused a second
                   time for the same configuration unless ``--rerun-reason`` explains why. Recorded in the test ledger.

Methods: ``diff_raw`` (the bar), ``diff_shared``, ``head_pretrained`` and ``head_random`` (the ablation). The success
rule is in the configuration: the head beats the bar only if the scene-resampled 95% interval of its pooled-F1
difference stays above zero for every seed.

Usage:
    python -m sat_change eval-head --config configs/head_ssl4eo.json --split dev
    python -m sat_change eval-head --config configs/head_ssl4eo.json --split test
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from sat_change.data.io import read_image
from sat_change.data.scenes import Scene, development_scenes, load_splits, split_scenes
from sat_change.evaluation import protocol
from sat_change.evaluation.metrics import best_f1_threshold
from sat_change.models import baselines
from sat_change.models.checkpoint import default_device, load_head_model
from sat_change.paths import ROOT

BAR = "diff_raw"
LEARNED = {"head_pretrained": "pretrained", "head_random": "random"}
# B02, B03, B04, B08 inside the 13-band stack (the four bands the v2 baselines were scored on).
BASELINE_BANDS = [1, 2, 3, 7]
BASELINES: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "diff_raw": baselines.raw_difference,
    "diff_shared": baselines.shared_difference,
}


def config_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    """The current commit, with ``+uncommitted`` when the working tree differs from it (the code run is then not that commit)."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return (commit or "unknown") + ("+uncommitted" if dirty else "")


def load_pair(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    return read_image(scene.before)[0], read_image(scene.after)[0]


def load_mask(scene: Scene) -> np.ndarray:
    if scene.mask is None:
        raise ValueError(f"scene {scene.key} has no mask")
    mask = read_image(scene.mask)[0]
    return mask.reshape(mask.shape[-2:]).astype(np.uint8)


def baseline_scores(name: str, scenes: list[Scene]) -> list[np.ndarray]:
    fn = BASELINES[name]
    scores = []
    for scene in scenes:
        before, after = load_pair(scene)
        scores.append(fn(before[BASELINE_BANDS], after[BASELINE_BANDS]))
    return scores


def summarize(scores: list[np.ndarray], masks: list[np.ndarray]) -> dict:
    """Development result for one score set: leave-one-scene-out cut, ranking metrics and the oracle upper bound."""
    pooled_scores, pooled_masks = protocol.pooled(scores, masks)
    oracle_threshold, oracle_f1 = best_f1_threshold(pooled_scores, pooled_masks)
    return {
        "threshold": protocol.fit_threshold(scores, masks),
        "loso": protocol.summarize_masks(scores, masks, protocol.loso_thresholds(scores, masks)),
        "ranking": protocol.summarize_ranking(scores, masks),
        "oracle": {"threshold": float(oracle_threshold), "f1": float(oracle_f1)},
    }


def verdict(comparisons: dict[str, dict]) -> str:
    """Whether the first method is better than the second: its interval is above zero for every seed (``better``),
    below zero for every seed (``worse``), or neither (``inconclusive``). For a method against the bar, ``better`` is
    the success rule."""
    lows = [c["pooled_f1_diff_ci95"][0] for c in comparisons.values()]
    highs = [c["pooled_f1_diff_ci95"][1] for c in comparisons.values()]
    if all(low > 0 for low in lows):
        return "better"
    if all(high < 0 for high in highs):
        return "worse"
    return "inconclusive"


def compare_runs(results: dict[str, dict[str, dict]], section: str) -> dict:
    """Paired comparisons (pooled-F1 difference with a scene-resampled interval) on matching seeds."""
    pairs = [("head_pretrained", BAR), ("head_pretrained", "diff_shared"), ("head_random", BAR), ("head_pretrained", "head_random")]
    out: dict[str, dict] = {}
    for a, b in pairs:
        if a not in results or b not in results:
            continue
        per_seed = {}
        for label, run in results[a].items():
            other = results[b].get(label) or results[b].get("-")
            if other is not None:
                per_seed[label] = protocol.compare(run[section], other[section])
        out[f"{a} vs {b}"] = {"per_seed": per_seed, "verdict": verdict(per_seed) if per_seed else None}
    return out


def learned_oof(out_dir: Path, variant: str, seed: int, scenes: list[Scene]) -> list[np.ndarray]:
    folder = out_dir / variant / f"seed{seed}" / "oof"
    missing = [s.key for s in scenes if not (folder / f"{s.key}.npy").exists()]
    if missing:
        raise SystemExit(f"missing out-of-fold scores in {folder}: {missing}. Run `python -m sat_change fit-head` first.")
    return [np.load(folder / f"{s.key}.npy") for s in scenes]


def run_dev(config: dict, config_path: Path, data: Path, splits: dict, out_dir: Path) -> dict:
    scenes = development_scenes(data, splits)
    masks = [load_mask(s) for s in scenes]
    results: dict[str, dict[str, dict]] = {}
    for name in BASELINES:
        results[name] = {"-": summarize(baseline_scores(name, scenes), masks)}
    for method, variant in LEARNED.items():
        results[method] = {f"seed{seed}": summarize(learned_oof(out_dir, variant, seed, scenes), masks) for seed in config["seeds"]}
    return {
        "config": config["name"], "config_sha256": config_hash(config_path), "commit": git_commit(),
        "rule": config["success_rule"], "scenes": [s.key for s in scenes],
        "methods": results, "comparisons": compare_runs(results, "loso"),
    }


def run_test(config: dict, dev: dict, data: Path, splits: dict, out_dir: Path, weights_dir: Path, device: str) -> dict:
    scenes = split_scenes(data, "test", splits)
    masks = [load_mask(s) for s in scenes]
    results: dict[str, dict[str, dict]] = {}
    for name in BASELINES:
        results[name] = {"-": test_result(baseline_scores(name, scenes), masks, dev["methods"][name]["-"]["threshold"])}
    pairs = [load_pair(s) for s in scenes]
    for method, variant in LEARNED.items():
        results[method] = {}
        for seed in config["seeds"]:
            label = f"seed{seed}"
            model = load_head_model(out_dir / variant / label / "final.pt", weights_dir, device)
            scores = [model.score_full(b, a, device) for b, a in pairs]
            results[method][label] = test_result(scores, masks, dev["methods"][method][label]["threshold"])
    return {"scenes": [s.key for s in scenes], "methods": results, "comparisons": compare_runs(results, "fixed")}


def test_result(scores: list[np.ndarray], masks: list[np.ndarray], threshold: float) -> dict:
    """Test result with a threshold fitted on the development scenes. The oracle is an upper bound, not a result."""
    pooled_scores, pooled_masks = protocol.pooled(scores, masks)
    oracle_threshold, oracle_f1 = best_f1_threshold(pooled_scores, pooled_masks)
    return {
        "threshold": float(threshold),
        "fixed": protocol.summarize_masks(scores, masks, [threshold] * len(scores)),
        "ranking": protocol.summarize_ranking(scores, masks),
        "oracle": {"threshold": float(oracle_threshold), "f1": float(oracle_f1)},
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--data", default=str(ROOT / "data" / "benchmark13"))
    p.add_argument("--splits", default=str(ROOT / "docs" / "data" / "splits_v2.json"))
    p.add_argument("--runs", default=None, help="default: outputs/head/<config name>")
    p.add_argument("--weights-dir", default=str(ROOT / "data" / "pretrained"))
    p.add_argument("--results", default=str(ROOT / "docs" / "data" / "foundation_results.json"))
    p.add_argument("--ledger", default=str(ROOT / "docs" / "data" / "v2_test_ledger.json"))
    p.add_argument("--rerun-reason", default=None)
    p.add_argument("--device", default=default_device())
    args = p.parse_args(argv)

    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    out_dir = Path(args.runs) if args.runs else ROOT / "outputs" / "head" / config["name"]
    splits = load_splits(args.splits)
    results_path = Path(args.results)
    report = json.loads(results_path.read_text()) if results_path.exists() else {}

    if args.split == "dev":
        report["dev"] = run_dev(config, config_path, Path(args.data), splits, out_dir)
        report.pop("test", None)  # a new dev result invalidates any earlier test pass
        for method, row in report["dev"]["methods"].items():
            f1 = np.mean([run["loso"]["pooled"]["f1"] for run in row.values()])
            print(f"dev {method:16s} pooled F1 (leave-one-scene-out cut) = {f1:.4f}")
        for name, entry in report["dev"]["comparisons"].items():
            print(f"dev {name}: {entry['verdict']}")
    else:
        dev = report.get("dev")
        if dev is None:
            raise SystemExit("run `eval-head --split dev` first")
        if dev["config_sha256"] != config_hash(config_path):
            raise SystemExit("the configuration changed after the development phase; rerun --split dev first")
        ledger_path = Path(args.ledger)
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
        earlier = [e for e in ledger if e["config"] == config["name"]]
        if earlier and not args.rerun_reason:
            raise SystemExit(f"the test split was already scored for config {config['name']!r} ({earlier[-1]['time']}). "
                             "Pass --rerun-reason to record why it is scored again.")
        report["test"] = run_test(config, dev, Path(args.data), splits, out_dir, Path(args.weights_dir), args.device)
        ledger.append({"config": config["name"], "commit": git_commit(),
                       "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                       "seeds": config["seeds"], "rerun_reason": args.rerun_reason})
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
        for method, row in report["test"]["methods"].items():
            f1 = np.mean([run["fixed"]["pooled"]["f1"] for run in row.values()])
            print(f"test {method:16s} pooled F1 = {f1:.4f}")
        for name, entry in report["test"]["comparisons"].items():
            print(f"test {name}: {entry['verdict']}")

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {results_path}")


if __name__ == "__main__":
    main()
