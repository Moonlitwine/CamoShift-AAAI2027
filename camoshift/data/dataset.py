from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

from .paired_manifest import SCHEMA, index_images_by_stem, parse_yolo_labels

ImageFile.LOAD_TRUNCATED_IMAGES = True


class PairedRGBIRDataset(Dataset):
    def __init__(
        self,
        *,
        data_root: str | Path | None = None,
        manifest_path: str | Path | None = None,
        split: str = "train",
        img_size: int = 640,
        max_objects: int | None = None,
        allowed_classes: tuple[int, ...] = (0, 1, 2, 3, 4),
        verify_labels: bool = False,
        limit: int | None = None,
    ):
        self.split = str(split)
        self.img_size = int(img_size)
        if max_objects is not None and (not isinstance(max_objects, int) or max_objects <= 0):
            raise ValueError("max_objects must be a positive integer or None")
        self.max_objects = max_objects
        self.allowed_classes = tuple(int(c) for c in allowed_classes)
        self.verify_labels = bool(verify_labels)
        self.manifest_sha256: str | None = None

        if manifest_path is not None:
            self._init_from_manifest(Path(manifest_path))
        elif data_root is not None:
            self._init_from_directory(Path(data_root))
        else:
            raise ValueError("Provide either manifest_path or data_root")

        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            self.entries = self.entries[: int(limit)]

    def _init_from_manifest(self, manifest_path: Path) -> None:
        manifest_path = manifest_path.resolve(strict=True)
        raw_bytes = manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        manifest = json.loads(raw_bytes)
        if manifest.get("schema") != SCHEMA:
            raise ValueError(f"Unrecognized manifest schema: {manifest.get('schema')}")
        if manifest.get("split") != self.split:
            raise ValueError(
                f"Requested split '{self.split}', manifest contains '{manifest.get('split')}'"
            )

        if not manifest["entries"]:
            raise ValueError(f"Empty manifest: {manifest_path}")
        self.entries = []
        for entry in manifest["entries"]:
            classes = entry["class_ids"]
            if len(classes) != len(entry["boxes_norm_cxcywh"]):
                raise ValueError(f"Mismatched box and class counts for {entry['name']}")
            if self.allowed_classes and any(c not in self.allowed_classes for c in classes):
                raise ValueError(f"Unexpected class in {entry['name']} from {manifest_path}")
            self.entries.append(
                {
                    "name": entry["name"],
                    "stem": entry["stem"],
                    "rgb_path": Path(entry["rgb"]["path"]),
                    "ir_path": Path(entry["ir"]["path"]),
                    "label_path": Path(entry["label_path"]),
                    "label_sha256": entry.get("label_sha256"),
                    "boxes_norm_cxcywh": entry["boxes_norm_cxcywh"],
                    "class_ids": entry["class_ids"],
                }
            )

    def _init_from_directory(self, data_root: Path) -> None:
        data_root = data_root.resolve(strict=True)
        rgb_dir = data_root / "visible" / self.split
        ir_dir = data_root / "infrared" / self.split
        label_dir = data_root / "labels" / self.split

        rgb_index = index_images_by_stem(rgb_dir)
        ir_index = index_images_by_stem(ir_dir)
        if not label_dir.is_dir():
            raise NotADirectoryError(label_dir)

        common_stems = sorted(set(rgb_index) & set(ir_index))
        self.entries = []
        for stem in common_stems:
            label_path = label_dir / f"{stem}.txt"
            if not label_path.is_file():
                continue
            self.entries.append(
                {
                    "name": f"{self.split}__{stem}",
                    "stem": stem,
                    "rgb_path": rgb_index[stem],
                    "ir_path": ir_index[stem],
                    "label_path": label_path,
                    "label_sha256": None,
                    "boxes_norm_cxcywh": None,
                    "class_ids": None,
                }
            )
        if not self.entries:
            raise ValueError(
                f"No valid paired RGB/IR/label triples found under {data_root} ({self.split})"
            )

    def __len__(self) -> int:
        return len(self.entries)

    def _load_image(self, path: Path) -> torch.Tensor:
        with Image.open(path) as img:
            img = img.convert("RGB").resize(
                (self.img_size, self.img_size), Image.Resampling.BILINEAR
            )
            arr = np.array(img, dtype=np.uint8, copy=True)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(torch.float32).div_(255.0)

    def _load_labels(self, entry: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if entry["boxes_norm_cxcywh"] is not None:
            if self.verify_labels and entry["label_sha256"] is not None:
                cur_sha = hashlib.sha256(entry["label_path"].read_bytes()).hexdigest()
                if cur_sha != entry["label_sha256"]:
                    raise RuntimeError(f"Label file changed since manifest: {entry['label_path']}")
            boxes_list = entry["boxes_norm_cxcywh"]
            cls_list = entry["class_ids"]
        else:
            text = entry["label_path"].read_text(encoding="utf-8-sig")
            parsed = parse_yolo_labels(
                text,
                label_path=str(entry["label_path"]),
                allowed_classes=self.allowed_classes,
            )
            boxes_list = parsed["boxes_norm_cxcywh"]
            cls_list = parsed["class_ids"]

        if not boxes_list:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

        boxes = torch.tensor(boxes_list, dtype=torch.float32).reshape(-1, 4)
        class_ids = torch.tensor(cls_list, dtype=torch.int64).reshape(-1)

        if self.max_objects is not None and len(boxes) > self.max_objects:
            areas = boxes[:, 2] * boxes[:, 3]
            indices = torch.argsort(areas, descending=True, stable=True)[: self.max_objects]
            boxes = boxes[indices]
            class_ids = class_ids[indices]

        return boxes, class_ids

    def __getitem__(self, index: int):
        entry = self.entries[index]
        ir = self._load_image(entry["ir_path"])
        rgb = self._load_image(entry["rgb_path"])
        boxes, class_ids = self._load_labels(entry)
        return ir, rgb, boxes, class_ids, int(len(boxes)), entry["name"]


def collate_paired_batch(samples):
    irs, rgbs, boxes_list, cls_list, counts, names = zip(*samples)
    max_objs = max(1, max(counts))
    batch_size = len(samples)
    padded_boxes = torch.zeros((batch_size, max_objs, 4), dtype=torch.float32)
    padded_classes = torch.full((batch_size, max_objs), -1, dtype=torch.int64)

    for i, (boxes, cls_ids, count) in enumerate(zip(boxes_list, cls_list, counts)):
        if count > 0:
            padded_boxes[i, :count] = boxes
            padded_classes[i, :count] = cls_ids

    return (
        torch.stack(irs, dim=0),
        torch.stack(rgbs, dim=0),
        padded_boxes,
        padded_classes,
        torch.tensor(counts, dtype=torch.int64),
        list(names),
    )


def _seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def build_dataloader(
    config: dict,
    split: str = "train",
    *,
    batch_size: int | None = None,
    shuffle: bool | None = None,
    num_workers: int | None = None,
    limit: int | None = None,
    pin_memory: bool = True,
) -> DataLoader:
    data_cfg = config["data"]
    manifests = data_cfg.get("manifests") or {}
    manifest_path = manifests.get(split)

    dataset = PairedRGBIRDataset(
        data_root=data_cfg["root"],
        manifest_path=manifest_path,
        split=split,
        img_size=int(data_cfg.get("img_size", 640)),
        max_objects=data_cfg.get("max_objects"),
        allowed_classes=tuple(data_cfg.get("allowed_classes", [0, 1, 2, 3, 4])),
        limit=limit,
    )

    if batch_size is None:
        if split == "train":
            batch_size = int(config["attack"]["batch_size"])
        else:
            batch_size = int(config["eval"]["batch_size"])
    if num_workers is None:
        if split == "train":
            num_workers = int(config["attack"].get("num_workers", 2))
        else:
            num_workers = int(config["eval"].get("num_workers", 2))
    if shuffle is None:
        shuffle = split == "train"

    generator = torch.Generator()
    generator.manual_seed(int(config["experiment"]["seed"]))

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        collate_fn=collate_paired_batch,
        generator=generator,
        worker_init_fn=_seed_worker,
        pin_memory=bool(pin_memory),
        drop_last=False,
    )
