"""Fit the change head on top of the frozen SSL4EO-S12 encoder, with scene-grouped cross-validation.

For every seed this does two things on the 14 development scenes (the train and validation scenes of the OSCD split):

1. K-fold cross-validation grouped by scene. Each fold trains a head on the other scenes and writes its change
   probabilities for the held-out scenes to ``oof/<scene>.npy``. These out-of-fold scores are the only ones used to
   fit thresholds, so no threshold is ever fitted on scenes its head trained on.
2. One final head trained on all 14 scenes, written to ``final.pt`` for the single test pass.

Test scenes are never opened here. Runs are resumable: finished folds and cached features are skipped.

Variants:
    pretrained   the SSL4EO-S12 weights
    random       the same architecture with random weights (the "does pretraining help" ablation)

Usage:
    python -m sat_change fit-head --config configs/head_ssl4eo.json --variant pretrained
    python -m sat_change fit-head --config configs/head_ssl4eo.json --variant random --seeds 42
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sat_change.data.scenes import development_scenes, load_splits
from sat_change.models.checkpoint import default_device
from sat_change.models.head import ChangeHead, SiameseChange
from sat_change.models.pretrained import WEIGHTS_FILE, WEIGHTS_SHA256, PretrainedEncoder, fetch_weights
from sat_change.paths import ROOT
from sat_change.training.features import STRIDES, SceneFeatures, scene_features

VARIANTS = ("pretrained", "random")


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch_size: int
    crop: int
    lr: float
    weight_decay: float
    pos_weight: float
    dice_weight: float
    folds: int
    width: int
    positive_fraction: float

    @classmethod
    def from_json(cls, section: dict, width: int) -> TrainConfig:
        return cls(width=width, **section)


def make_folds(keys: list[str], k: int, seed: int) -> list[list[str]]:
    """Split scene keys into ``k`` groups of near-equal size, deterministically for a seed."""
    if not 2 <= k <= len(keys):
        raise ValueError(f"folds must be between 2 and the number of scenes ({len(keys)}), not {k}")
    shuffled = sorted(keys)
    random.Random(seed).shuffle(shuffled)
    return [sorted(shuffled[i::k]) for i in range(k)]


def build_encoder(variant: str, seed: int, weights_dir: Path) -> PretrainedEncoder:
    if variant == "pretrained":
        return PretrainedEncoder(fetch_weights(weights_dir))
    if variant == "random":
        torch.manual_seed(seed)
        return PretrainedEncoder(None)
    raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")


def sample_batch(scenes: list[SceneFeatures], positives: list[np.ndarray], cfg: TrainConfig, rng: np.random.Generator):
    """Random aligned crops of the cached maps: two lists of per-scale tensors and the target mask."""
    crop = cfg.crop
    before: list[list[torch.Tensor]] = [[] for _ in STRIDES]
    after: list[list[torch.Tensor]] = [[] for _ in STRIDES]
    targets = []
    for _ in range(cfg.batch_size):
        index = int(rng.integers(len(scenes)))
        scene, changed = scenes[index], positives[index]
        h, w = scene.size
        y_max, x_max = ((h - crop) // 32) * 32, ((w - crop) // 32) * 32
        if len(changed) and rng.random() < cfg.positive_fraction:
            py, px = changed[int(rng.integers(len(changed)))]
            y0 = int(np.clip(((py - rng.integers(crop)) // 32) * 32, 0, y_max))
            x0 = int(np.clip(((px - rng.integers(crop)) // 32) * 32, 0, x_max))
        else:
            y0, x0 = 32 * int(rng.integers(y_max // 32 + 1)), 32 * int(rng.integers(x_max // 32 + 1))
        for i, stride in enumerate(STRIDES):
            window = (slice(None), slice(y0 // stride, (y0 + crop) // stride), slice(x0 // stride, (x0 + crop) // stride))
            before[i].append(scene.before[i][window])
            after[i].append(scene.after[i][window])
        targets.append(torch.from_numpy(scene.mask[y0:y0 + crop, x0:x0 + crop].astype(np.float32)))
    stack = lambda groups: [torch.stack(g).float() for g in groups]  # noqa: E731
    return stack(before), stack(after), torch.stack(targets)[:, None]


def loss_fn(logits: torch.Tensor, target: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Weighted binary cross-entropy plus soft Dice; changed pixels are a few percent of every scene."""
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(cfg.pos_weight))
    prob = torch.sigmoid(logits)
    dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
    return bce + cfg.dice_weight * dice


def train_head(scenes: list[SceneFeatures], cfg: TrainConfig, seed: int, device: str = "cpu") -> ChangeHead:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    positives = [np.argwhere(s.mask) for s in scenes]
    head = ChangeHead(width=cfg.width).to(device).train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps)
    for _ in range(cfg.steps):
        before, after, target = sample_batch(scenes, positives, cfg, rng)
        logits = head([f.to(device) for f in before], [f.to(device) for f in after], (cfg.crop, cfg.crop))
        loss = loss_fn(logits, target.to(device), cfg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return head.eval()


@torch.no_grad()
def predict_scene(head: ChangeHead, scene: SceneFeatures, device: str = "cpu") -> np.ndarray:
    """Change probability (H x W) for a scene whose feature maps are cached."""
    head.eval()
    before = [f[None].float().to(device) for f in scene.before]
    after = [f[None].float().to(device) for f in scene.after]
    padded = (before[0].shape[-2] * 2, before[0].shape[-1] * 2)
    prob = torch.sigmoid(head(before, after, padded))[0, 0, : scene.size[0], : scene.size[1]]
    return prob.cpu().numpy()


def save_final(head: ChangeHead, path: Path, cfg: TrainConfig, variant: str, seed: int, encoder: PretrainedEncoder) -> None:
    payload: dict = {
        "head": head.state_dict(),
        "config": {"width": cfg.width, "variant": variant, "seed": seed},
        "encoder": {"variant": variant, "weights_file": WEIGHTS_FILE if variant == "pretrained" else None,
                    "sha256": WEIGHTS_SHA256 if variant == "pretrained" else None},
    }
    if variant == "random":  # a random encoder cannot be re-downloaded, so it travels with the head
        payload["encoder_state"] = encoder.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def run_seed(variant: str, seed: int, cfg: TrainConfig, scenes_dir: Path, out: Path, weights_dir: Path,
             splits_path: Path, device: str) -> None:
    splits = load_splits(splits_path)
    scenes = development_scenes(scenes_dir, splits)
    encoder = build_encoder(variant, seed, weights_dir)
    model = SiameseChange(encoder).to(device)
    cache = out.parent / ("cache_pretrained" if variant == "pretrained" else f"cache_random_seed{seed}")
    features = {s.key: scene_features(model, s, cache, device) for s in scenes}
    folds = make_folds(sorted(features), cfg.folds, seed)
    run = out / f"seed{seed}"
    for index, held_out in enumerate(folds):
        if all((run / "oof" / f"{key}.npy").exists() for key in held_out):
            continue
        started = time.time()
        head = train_head([features[k] for k in features if k not in held_out], cfg, seed * 100 + index, device)
        for key in held_out:
            (run / "oof").mkdir(parents=True, exist_ok=True)
            np.save(run / "oof" / f"{key}.npy", predict_scene(head, features[key], device))
        print(f"{variant} seed {seed} fold {index + 1}/{len(folds)} held out {held_out} ({time.time() - started:.0f}s)")
    if not (run / "final.pt").exists():
        head = train_head(list(features.values()), cfg, seed * 100 + len(folds), device)
        save_final(head, run / "final.pt", cfg, variant, seed, encoder)
        print(f"{variant} seed {seed} final head written")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seeds", type=int, nargs="+", help="default: the seeds in the config")
    p.add_argument("--data", default=str(ROOT / "data" / "benchmark13"))
    p.add_argument("--splits", default=str(ROOT / "docs" / "data" / "splits_v2.json"))
    p.add_argument("--out", default=None, help="default: outputs/head/<config name>/<variant>")
    p.add_argument("--weights-dir", default=str(ROOT / "data" / "pretrained"))
    p.add_argument("--device", default=default_device())
    args = p.parse_args(argv)

    config = json.loads(Path(args.config).read_text())
    cfg = TrainConfig.from_json(config["train"], config["head"]["width"])
    out = Path(args.out) if args.out else ROOT / "outputs" / "head" / config["name"] / args.variant
    for seed in args.seeds or config["seeds"]:
        run_seed(args.variant, seed, cfg, Path(args.data), out, Path(args.weights_dir), Path(args.splits), args.device)


if __name__ == "__main__":
    main()
