"""Package a fitted head for release: the head, the threshold to use with it, and where everything came from.

The result is one small ``.pt`` file (tensors and plain values only) for the dashboard and ``detect``. It does not
contain the SSL4EO-S12 encoder weights: those are fetched from their public source and hash-checked on first use, so
any release must keep the CC-BY-4.0 credit to the SSL4EO-S12 authors. Weights belong in a GitHub Release, never in git.

The seed is chosen from the *development* results (highest pooled F1 under the leave-one-scene-out cut), never from the
test scenes. The threshold is the one fitted on the development scenes for that seed.

Usage:
    python -m sat_change export-head --config configs/head_ssl4eo.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from sat_change.models.pretrained import WEIGHTS_FILE, WEIGHTS_LICENSE, WEIGHTS_SHA256
from sat_change.paths import ROOT

ATTRIBUTION = (
    "Encoder weights: SSL4EO-S12 (Wang et al., https://arxiv.org/abs/2211.07044), MoCo ResNet-50 on 13 Sentinel-2 bands, "
    "converted by TorchGeo. Licence CC-BY-4.0."
)


def best_dev_seed(results: dict, method: str = "head_pretrained") -> str:
    """The seed label with the highest pooled development F1."""
    runs = results["dev"]["methods"][method]
    return max(runs, key=lambda label: runs[label]["loso"]["pooled"]["f1"])


def export(final: Path, out: Path, threshold: float, meta: dict) -> None:
    payload = torch.load(final, map_location="cpu", weights_only=True)
    if payload["encoder"]["variant"] != "pretrained":
        raise SystemExit("only a head fitted on the pretrained encoder is released")
    payload["threshold"] = float(threshold)
    payload["release"] = meta
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--results", default=str(ROOT / "docs" / "data" / "foundation_results.json"))
    p.add_argument("--runs", default=None, help="default: outputs/head/<config name>")
    p.add_argument("--out", default=None, help="default: outputs/release/<config name>_<seed>.pt")
    p.add_argument("--seed", default=None, help="seed label such as seed44; default: best on the development scenes")
    args = p.parse_args(argv)

    config = json.loads(Path(args.config).read_text())
    results = json.loads(Path(args.results).read_text())
    label = args.seed or best_dev_seed(results)
    run = results["dev"]["methods"]["head_pretrained"][label]
    runs = Path(args.runs) if args.runs else ROOT / "outputs" / "head" / config["name"]
    out = Path(args.out) if args.out else ROOT / "outputs" / "release" / f"{config['name']}_{label}.pt"
    meta = {
        "name": config["name"], "seed": label, "config_sha256": results["dev"]["config_sha256"],
        "commit": results["dev"]["commit"], "encoder_weights": WEIGHTS_FILE, "encoder_sha256": WEIGHTS_SHA256,
        "encoder_licence": WEIGHTS_LICENSE, "attribution": ATTRIBUTION,
        "dev_pooled_f1": run["loso"]["pooled"]["f1"],
        "test_pooled_f1": results["test"]["methods"]["head_pretrained"][label]["fixed"]["pooled"]["f1"] if "test" in results else None,
        "bands": "13 Sentinel-2 L1C bands, B1 to B12 with B8A after B8, raw digital numbers",
    }
    export(runs / "pretrained" / label / "final.pt", out, run["threshold"], meta)
    print(f"wrote {out} (threshold {run['threshold']:.4f}, {label})")


if __name__ == "__main__":
    main()
