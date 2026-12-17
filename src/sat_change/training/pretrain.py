"""Contrastive (SimCLR-style) pretraining on unlabelled imagery.

Example:
    python -m sat_change train --data data/synthetic/images --output outputs/pretrain --epochs 10
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sat_change.data.pairs import ContrastivePatchDataset, TemporalPairDataset
from sat_change.models.checkpoint import default_device
from sat_change.models.encoder import SatelliteEncoder, dense_temporal_loss, nt_xent

log = logging.getLogger("sat_change.training.pretrain")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Contrastive pretraining on unlabelled satellite imagery")
    p.add_argument("--data", required=True, help="directory of .npy/.tif imagery (masks are ignored)")
    p.add_argument("--output", required=True, help="directory for checkpoints and history.json")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=64)
    p.add_argument("--samples-per-epoch", type=int, default=4096)
    p.add_argument("--bands", type=int, default=4)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--pair-weight", type=float, default=0.0,
                   help="weight of the dense temporal loss on co-located before/after patches (0 = off, the v1 objective)")
    p.add_argument("--pair-points", type=int, default=16, help="positions sampled per patch and feature stage")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--resume", action="store_true",
                   help="continue from <output>/last.pt if it exists; the result is identical to an uninterrupted run")
    p.add_argument("--stop-after", type=int, help="stop after this epoch (to be continued later with --resume)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=default_device())
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    if args.samples_per_epoch < args.batch_size:
        raise SystemExit("--samples-per-epoch must be at least --batch-size")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dataset = ContrastivePatchDataset(args.data, args.patch_size, args.samples_per_epoch, args.bands)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=args.device.startswith("cuda"),
    )
    pair_loader = None
    if args.pair_weight > 0:
        pairs = TemporalPairDataset(args.data, args.patch_size, args.samples_per_epoch, args.bands)
        pair_loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    model = SatelliteEncoder(args.bands, args.width, args.projection_dim).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    config = vars(args)
    best_loss = float("inf")
    history: list[dict[str, float]] = []
    start_epoch = 1
    if args.resume and (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=args.device, weights_only=False)
        if "rng" not in saved:
            raise SystemExit(f"{out / 'last.pt'} was written without resume information; delete it and start again")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best_loss, start_epoch = saved["history"], saved["best_loss"], saved["epoch"] + 1
        # Restoring every random stream makes the remaining epochs draw the same patches and augmentations.
        random.setstate(saved["rng"]["python"])
        np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"])
        log.info("resuming after epoch %d", saved["epoch"])
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total = 0.0
        total_pair = 0.0
        pair_batches = iter(pair_loader) if pair_loader is not None else None
        for x1, x2 in loader:
            x1, x2 = x1.to(args.device), x2.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = nt_xent(model(x1), model(x2), args.temperature)
            if pair_batches is not None:
                before, after = next(pair_batches)
                pair_loss = dense_temporal_loss(model.features(before.to(args.device)), model.features(after.to(args.device)),
                                                args.pair_points, args.temperature)
                loss = loss + args.pair_weight * pair_loss
                total_pair += pair_loss.item()
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()

        avg = total / len(loader)
        history.append({"epoch": epoch, "loss": avg})
        if pair_loader is not None:
            history[-1]["pair_loss"] = total_pair / len(loader)
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "loss": avg,
            "config": config,
        }
        if avg < best_loss:
            best_loss = avg
            torch.save(state, out / "best.pt")
        resume_state = {
            **state,
            "scheduler": scheduler.state_dict(),
            "history": history,
            "best_loss": best_loss,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
        }
        torch.save(resume_state, out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")  # atomic: a kill mid-write cannot leave a broken last.pt
        log.info("epoch=%03d loss=%.5f", epoch, avg)
        if args.stop_after is not None and epoch >= args.stop_after and epoch < args.epochs:
            log.info("stopping after epoch %d as requested; continue with --resume", epoch)
            return

    (out / "history.json").write_text(json.dumps(history, indent=2))
    log.info("wrote checkpoints and history to %s", out)


if __name__ == "__main__":
    main()
