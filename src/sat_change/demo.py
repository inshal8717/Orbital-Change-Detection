"""Quick end-to-end smoke test: generate or use data, pretrain briefly, evaluate.

Uses real data from ``data/real`` when it contains image pairs and masks; otherwise generates synthetic
scenes. This is a check that the pipeline runs, not a measure of accuracy.

Usage (from the repo root):
    python -m sat_change demo --synthetic     # always synthetic, about a minute on CPU
    python -m sat_change demo                 # real data if present, otherwise synthetic
"""

from __future__ import annotations

import argparse

from sat_change.data import synthetic
from sat_change.data.io import discover_masks, pair_images
from sat_change.evaluation import single as evaluate
from sat_change.paths import DATA, ROOT
from sat_change.training import pretrain as train

REAL_ROOT = DATA / "real"
SYNTH_ROOT = DATA / "synthetic"
DEMO_OUT = ROOT / "outputs" / "demo"


def has_real_data() -> bool:
    """True when ``data/real`` has at least one image pair and at least one mask."""
    return REAL_ROOT.is_dir() and bool(pair_images(REAL_ROOT)) and bool(discover_masks(REAL_ROOT))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--real", action="store_true", help="use data/real (requires image pairs and masks)")
    mode.add_argument("--synthetic", action="store_true", help="always generate fresh synthetic scenes")
    args = parser.parse_args(argv)

    use_real = args.real or (not args.synthetic and has_real_data())
    if use_real:
        data_root = REAL_ROOT
        print(f"Using real satellite data from {data_root}")
    else:
        data_root = SYNTH_ROOT
        print("Generating synthetic data...")
        synthetic.main(["--output", str(SYNTH_ROOT), "--scenes", "8", "--size", "96"])

    # Synthetic data keeps imagery in images/; real data is already per-scene.
    images_dir = data_root if use_real else data_root / "images"
    print(f"Pretraining on {images_dir}...")
    train.main([
        "--data", str(images_dir),
        "--output", str(DEMO_OUT),
        "--epochs", "2",
        "--samples-per-epoch", "128",
        "--batch-size", "16",
        "--patch-size", "48",
    ])

    # Masks are found recursively, so both the flat synthetic layout and the per-scene real layout work.
    print(f"Evaluating on {data_root} with masks found under it...")
    evaluate.main([
        "--images", str(data_root),
        "--masks", str(data_root),
        "--checkpoint", str(DEMO_OUT / "best.pt"),
        "--output", str(DEMO_OUT / "metrics.json"),
    ])


if __name__ == "__main__":
    main()
