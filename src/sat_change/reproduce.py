"""Reproduce the synthetic held-out results shown in the README.

Generates 12 synthetic scenes, pretrains on scenes 0-7 (imagery only, no masks), and scores every method
on scenes 8-11, which the model never sees during training. The per-method averages are written to
``docs/data/synthetic_results.json``, and the README table is generated from that file by ``tables``.

Usage (from the repo root, after installing the package):
    python -m sat_change reproduce
    python -m sat_change tables
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from sat_change.data import synthetic
from sat_change.data.io import discover_masks, pair_images, read_image, scene_key
from sat_change.evaluation import single as evaluate
from sat_change.evaluation.metrics import rank_auc, segmentation_metrics
from sat_change.evaluation.postprocess import binary_mask
from sat_change.example_images import per_photo_difference, raw_difference, shared_difference
from sat_change.models.checkpoint import load_model
from sat_change.models.encoder import SatelliteEncoder
from sat_change.models.inference import score_pair
from sat_change.paths import DATA_DOCS, ROOT
from sat_change.training import pretrain as train

TRAIN_SCENES = range(0, 8)
HELDOUT_SCENES = range(8, 12)
DEFAULT_RESULTS = DATA_DOCS / "synthetic_results.json"


def compare_baselines(heldout: Path, checkpoint: Path) -> dict[str, dict[str, float]]:
    """Held-out metrics for the trained encoder and baselines, averaged over scenes.

    "trained" is the current method: one brightness stretch shared by both dates.
    "trained_per_photo" is the same weights scored with each date stretched on its own, which was the
    original flaw. "untrained" is the same architecture with random weights. The three "diff" rows are
    plain colour differences with a shared stretch, a per-photo stretch, and no stretch at all.
    """
    masks = {scene_key(p): p for p in discover_masks(heldout)}
    trained = load_model(checkpoint)
    torch.manual_seed(0)
    random_encoder = SatelliteEncoder(4, 32, 128).eval()

    def network(model, stretch):
        return lambda b, a: score_pair(model, b, a, tile_size=96, overlap=16, stretch=stretch)[0]

    scorers = {
        "trained": network(trained, "shared"),
        "trained_per_photo": network(trained, "per_photo"),
        "untrained": network(random_encoder, "shared"),
        "diff_shared": shared_difference,
        "diff_per_photo": per_photo_difference,
        "diff_raw": raw_difference,
    }
    per_scene: dict[str, list[dict[str, float]]] = {name: [] for name in scorers}
    for before, after in pair_images(heldout):
        key = scene_key(before)
        target = read_image(masks[key])[0][0] > 0.5
        for name, score_fn in scorers.items():
            score = score_fn(before, after)
            pred, _ = binary_mask(score)
            per_scene[name].append({**segmentation_metrics(pred, target), "auroc": rank_auc(score, target)})
    return {
        name: {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
        for name, rows in per_scene.items()
    }


def scene_files(scene: int, kind: str) -> list[str]:
    key = f"scene{scene:03d}"
    if kind == "images":
        return [f"{key}_20230101.npy", f"{key}_20240101.npy"]
    return [f"{key}.npy"]


def copy_scenes(src: Path, dst: Path, scenes, include_masks: bool) -> None:
    (dst / "images").mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        for name in scene_files(scene, "images"):
            shutil.copy2(src / "images" / name, dst / "images" / name)
        if include_masks:
            (dst / "masks").mkdir(parents=True, exist_ok=True)
            mask = scene_files(scene, "masks")[0]
            shutil.copy2(src / "masks" / mask, dst / "masks" / mask)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--work", default=str(ROOT / "data" / "reproduce"), help="scratch directory for data and checkpoints")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS), help="where to write the per-method averages")
    args = parser.parse_args(argv)

    work = Path(args.work)
    synth = work / "synthetic"
    train_dir = work / "train"
    heldout_dir = work / "heldout"
    outputs = work / "outputs"
    for d in (train_dir, heldout_dir):
        shutil.rmtree(d, ignore_errors=True)

    print("1/5 generating 12 synthetic scenes")
    synthetic.main(["--output", str(synth), "--scenes", "12", "--size", "96", "--seed", "7"])

    print("2/5 splitting: scenes 0-7 for pretraining, 8-11 held out")
    copy_scenes(synth, train_dir, TRAIN_SCENES, include_masks=False)
    copy_scenes(synth, heldout_dir, HELDOUT_SCENES, include_masks=True)

    print(f"3/5 pretraining for {args.epochs} epochs on CPU")
    train.main([
        "--data", str(train_dir), "--output", str(outputs), "--epochs", str(args.epochs),
        "--samples-per-epoch", "1024", "--batch-size", "32", "--patch-size", "48",
        "--seed", "42", "--device", "cpu",
    ])

    print("4/5 evaluating on the held-out scenes")
    evaluate.main([
        "--images", str(heldout_dir), "--masks", str(heldout_dir), "--checkpoint", str(outputs / "best.pt"),
        "--output", str(outputs / "metrics.json"), "--device", "cpu", "--tile-size", "96", "--overlap", "16",
    ])

    print("5/5 comparing against baselines on the same held-out scenes")
    baselines = compare_baselines(heldout_dir, outputs / "best.pt")
    for name, summary in baselines.items():
        print(f"  {name:20s} AUROC={summary['auroc']:.3f}  F1={summary['f1']:.3f}  IoU={summary['iou']:.3f}")

    results = Path(args.results)
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(baselines, indent=2) + "\n")
    print(f"wrote {results}")
    print("Next: python -m sat_change tables   (updates the README table)")


if __name__ == "__main__":
    main()
