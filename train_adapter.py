from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camoshift.data import build_dataloader
from camoshift.data.cdupatch import PixelBatches, split_pixels
from camoshift.models import RGB2IRAdapter


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@torch.no_grad()
def evaluate_adapter(
    adapter: RGB2IRAdapter,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    max_pixels: int,
    max_steps: int | None = None,
) -> float:
    adapter.eval()
    total_loss = 0.0
    pixels = 0
    for step, batch in enumerate(dataloader):
        if max_steps is not None and step >= max_steps:
            break
        imgs_ir, imgs_rgb = batch[0].to(device), batch[1].to(device)
        ir_gray = imgs_ir.mean(dim=1, keepdim=True)

        rgb_pix = imgs_rgb.permute(0, 2, 3, 1).reshape(-1, 3)
        ir_pix = ir_gray.permute(0, 2, 3, 1).reshape(-1, 1)
        if rgb_pix.shape[0] > max_pixels:
            idx = torch.randperm(rgb_pix.shape[0], device=device)[:max_pixels]
            rgb_pix = rgb_pix[idx]
            ir_pix = ir_pix[idx]

        pred = adapter(rgb_pix[:, :, None, None]).reshape(-1, 1)
        total_loss += float(criterion(pred, ir_pix).item()) * ir_pix.numel()
        pixels += ir_pix.numel()
    if not pixels:
        raise RuntimeError("No validation pixels for adapter fitting")
    if not math.isfinite(total_loss):
        raise RuntimeError("Non-finite adapter validation loss")
    return total_loss / pixels


def main():
    parser = argparse.ArgumentParser(description="Train the RGB-to-IR adapter on paired images.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--cdupatch-dir",
        type=Path,
        help="Fit on CDUPatch gradient_images/{vis,infra} instead of DroneVehicle pairs.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Limit steps per epoch (debug/smoke)"
    )
    parser.add_argument("--limit-samples", type=int, default=None)
    args = parser.parse_args()

    if args.cdupatch_dir and args.limit_samples is not None:
        parser.error("--limit-samples only applies to DroneVehicle. Use --max-steps for pixels.")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed_everything(int(cfg["experiment"]["seed"]))
    device = torch.device(cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu")

    adapter_cfg = cfg["adapter"].copy()
    source = "DroneVehicle"
    if args.cdupatch_dir:
        adapter_cfg.update(epochs=20, batch_size=2048, learning_rate=1e-4)
        source = "CDUPatch"
    epochs = int(args.epochs if args.epochs is not None else adapter_cfg.get("epochs", 20))
    batch_size = int(
        args.batch_size if args.batch_size is not None else adapter_cfg.get("batch_size", 16)
    )
    lr = float(args.lr if args.lr is not None else adapter_cfg.get("learning_rate", 0.01))
    max_pixels = (
        batch_size if args.cdupatch_dir else int(adapter_cfg.get("max_pixels_per_batch", 5000))
    )
    if epochs <= 0 or batch_size <= 0 or max_pixels <= 0:
        parser.error("epochs, batch_size and max_pixels_per_batch must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if not math.isfinite(lr) or lr <= 0:
        parser.error("The adapter learning rate must be finite and positive")
    save_path = (
        args.save_path.resolve()
        if args.save_path is not None
        else resolve_path(adapter_cfg.get("save_path", "./weights/adapter.pth"))
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if args.cdupatch_dir:
        train_pixels, val_pixels = split_pixels(args.cdupatch_dir.expanduser())
        train_loader = PixelBatches(train_pixels, batch_size, shuffle=True)
        val_loader = PixelBatches(val_pixels, batch_size, shuffle=False)
    else:
        train_loader = build_dataloader(
            cfg, split="train", batch_size=batch_size, shuffle=True, limit=args.limit_samples
        )
        val_loader = build_dataloader(
            cfg, split="val", batch_size=batch_size, shuffle=False, limit=args.limit_samples
        )

    adapter = RGB2IRAdapter(hidden_dim=int(adapter_cfg.get("hidden_dim", 16))).to(device)
    optimizer = optim.Adam(adapter.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        adapter.train()
        running_loss = 0.0
        pixels = 0
        pbar = tqdm(
            enumerate(train_loader),
            total=min(len(train_loader), args.max_steps) if args.max_steps else len(train_loader),
            desc=f"Adapter {epoch}/{epochs}",
            dynamic_ncols=True,
            disable=None,
            leave=False,
        )
        for step, batch in pbar:
            if args.max_steps is not None and step >= args.max_steps:
                break
            imgs_ir, imgs_rgb = batch[0].to(device), batch[1].to(device)
            ir_gray = imgs_ir.mean(dim=1, keepdim=True)

            rgb_pix = imgs_rgb.permute(0, 2, 3, 1).reshape(-1, 3)
            ir_pix = ir_gray.permute(0, 2, 3, 1).reshape(-1, 1)
            if rgb_pix.shape[0] > max_pixels:
                idx = torch.randperm(rgb_pix.shape[0], device=device)[:max_pixels]
                rgb_pix = rgb_pix[idx]
                ir_pix = ir_pix[idx]

            pred = adapter(rgb_pix[:, :, None, None]).reshape(-1, 1)
            loss = criterion(pred, ir_pix)
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite adapter loss at epoch {epoch} step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss_value * ir_pix.numel()
            pixels += ir_pix.numel()

        if not pixels:
            raise RuntimeError("No training pixels for adapter fitting")
        train_mse = running_loss / pixels
        val_mse = evaluate_adapter(
            adapter, val_loader, criterion, device, max_pixels, args.max_steps
        )
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})

        if val_mse < best_val:
            best_val = val_mse
            torch.save(adapter.state_dict(), save_path)

    last_path = save_path.with_name("adapter_last.pth")
    torch.save(adapter.state_dict(), last_path)
    (save_path.parent / "adapter_history.json").write_text(
        json.dumps(
            {
                "source": source,
                "seed": int(cfg["experiment"]["seed"]),
                "batch_size": batch_size,
                "learning_rate": lr,
                "best_val_mse": best_val,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Adapter training complete | Best validation MSE {best_val:.6f}")
    print(f"Saved to {os.path.relpath(save_path)}")


if __name__ == "__main__":
    main()
