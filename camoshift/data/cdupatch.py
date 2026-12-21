from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def gradient_pairs(root: Path) -> list[tuple[Path, Path]]:

    def index(folder: Path) -> dict[str, Path]:
        files = {}
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            if path.stem in files:
                raise ValueError(f"Duplicate stem {path.stem!r} in {folder}")
            files[path.stem] = path
        return files

    vis, ir = index(root / "vis"), index(root / "infra")
    if vis.keys() != ir.keys():
        raise ValueError(f"Unpaired CDUPatch stems: {sorted(vis.keys() ^ ir.keys())}")
    if not vis:
        raise ValueError(f"No paired gradient images in {root}")
    return [(vis[k], ir[k]) for k in sorted(vis)]


def check_gradients(root: Path) -> str:
    pairs = gradient_pairs(root)
    for pair in pairs:
        for path in pair:
            with Image.open(path) as im:
                im.load()
    return f"{len(pairs)} CDUPatch gradient pairs decoded"


def split_pixels(root: Path, size: int = 500) -> tuple[torch.Tensor, torch.Tensor]:
    rows = []
    for visible, infrared in gradient_pairs(root):
        with Image.open(visible) as im:
            rgb = np.asarray(im.resize((size, size)).convert("RGB"))
        with Image.open(infrared) as im:
            ir = np.asarray(im.resize((size, size)).convert("L"))
        rows.append(np.column_stack((rgb.reshape(-1, 3), ir.reshape(-1))))
    pixels = np.concatenate(rows)
    order = np.random.RandomState(42).permutation(len(pixels))
    shuffled = torch.from_numpy(pixels[order]).float().div_(255.0)
    n_val = (len(pixels) + 4) // 5
    return shuffled[n_val:], shuffled[:n_val]


class PixelBatches:
    def __init__(self, pixels: torch.Tensor, batch_size: int, *, shuffle: bool):
        if batch_size <= 0:
            raise ValueError("Pixel batch size must be positive")
        self.pixels = pixels
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return (len(self.pixels) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        data = self.pixels
        if self.shuffle:
            data = data.index_select(0, torch.randperm(len(data)))
        for xy in data.split(self.batch_size):
            yield xy[:, 3:, None, None], xy[:, :3, None, None]
