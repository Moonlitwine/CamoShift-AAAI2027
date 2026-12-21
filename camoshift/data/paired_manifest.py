from __future__ import annotations

import hashlib
import io
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SCHEMA = "camoshift_normalized_pairs_v1"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_images_by_stem(directory: Path) -> dict[str, Path]:
    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    result: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in result:
                raise ValueError(f"Duplicate image stem in one modality: {path.stem}")
            result[path.stem] = path
    return result


def parse_yolo_labels(
    text: str,
    *,
    label_path: str,
    allowed_classes: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict:
    boxes: list[list[float]] = []
    classes: list[int] = []
    invalid_objects: list[dict] = []
    nonempty_lines = 0
    allowed_set = set(allowed_classes)

    for line_number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        nonempty_lines += 1
        if len(fields) != 5:
            raise ValueError(
                f"{label_path}:{line_number}: expected 5 YOLO fields (class cx cy w h)"
            )
        try:
            values = [float(x) for x in fields]
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_number}: nonnumeric label") from exc
        if not all(math.isfinite(x) for x in values):
            raise ValueError(f"{label_path}:{line_number}: nonfinite label")

        cls, cx, cy, width, height = values
        cls_int = int(cls)
        if cls != cls_int or (allowed_set and cls_int not in allowed_set):
            raise ValueError(f"{label_path}:{line_number}: unexpected class {cls}")
        if not (
            0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= width <= 1.0 and 0.0 <= height <= 1.0
        ):
            raise ValueError(
                f"{label_path}:{line_number}: fields must be normalized cxcywh in [0, 1]"
            )
        if width <= 0.0 or height <= 0.0:
            invalid_objects.append(
                {
                    "line": line_number,
                    "reason": "zero_area",
                    "class_id": cls_int,
                    "box_cxcywh": [cx, cy, width, height],
                }
            )
            continue
        boxes.append([cx, cy, width, height])
        classes.append(cls_int)

    return {
        "boxes_norm_cxcywh": boxes,
        "class_ids": classes,
        "label_nonempty_lines": nonempty_lines,
        "invalid_objects": invalid_objects,
    }


def inspect_image(path: Path) -> dict:
    data = Path(path).read_bytes()
    if not data:
        raise ValueError("zero_bytes")
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        size, mode = list(image.size), image.mode
        image.convert("RGB").load()
    return {
        "path": str(Path(path).resolve()),
        "bytes": len(data),
        "sha256": sha256_bytes(data),
        "size": size,
        "original_mode": mode,
    }


def build_manifest(
    rgb_dir: Path,
    ir_dir: Path,
    label_dir: Path,
    *,
    split: str,
    workers: int = 2,
    allowed_classes: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict:
    if not split or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in split
    ):
        raise ValueError("split must be a nonempty simple identifier")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")

    rgb = index_images_by_stem(rgb_dir)
    infrared = index_images_by_stem(ir_dir)
    label_dir = Path(label_dir).resolve(strict=True)
    if not label_dir.is_dir():
        raise NotADirectoryError(label_dir)

    stems = sorted(set(rgb) | set(infrared))
    if not stems:
        raise ValueError("No RGB or IR images found")

    def inspect_stem(stem: str):
        base = {"stem": stem, "name": f"{split}__{stem}"}
        missing = [name for name, idx in (("rgb", rgb), ("ir", infrared)) if stem not in idx]
        if missing:
            return None, {**base, "reason": "missing_" + "_and_".join(missing)}
        label_path = label_dir / f"{stem}.txt"
        if not label_path.is_file():
            return None, {**base, "reason": "missing_label", "path": str(label_path)}

        info = {}
        for modality, path in (("rgb", rgb[stem]), ("ir", infrared[stem])):
            try:
                info[modality] = inspect_image(path)
            except (OSError, ValueError, SyntaxError) as exc:
                return None, {
                    **base,
                    "reason": f"{modality}_unreadable",
                    "path": str(path),
                    "error": f"{type(exc).__name__}: {exc}",
                }

        if info["rgb"]["size"] != info["ir"]["size"]:
            return None, {
                **base,
                "reason": "paired_size_mismatch",
                "rgb": info["rgb"]["size"],
                "ir": info["ir"]["size"],
            }

        label_bytes = label_path.read_bytes()
        parsed = parse_yolo_labels(
            label_bytes.decode("utf-8-sig"),
            label_path=str(label_path),
            allowed_classes=allowed_classes,
        )
        return {
            **base,
            **info,
            "label_path": str(label_path.resolve()),
            "label_sha256": sha256_bytes(label_bytes),
            **parsed,
        }, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(inspect_stem, stems))

    entries = [entry for entry, excluded in checked if entry is not None]
    excluded = [excl for entry, excl in checked if excl is not None]
    if not entries:
        raise ValueError("No valid paired images remain")

    invalid_count = sum(len(entry["invalid_objects"]) for entry in entries)
    return {
        "schema": SCHEMA,
        "split": split,
        "roots": {
            "rgb": str(Path(rgb_dir).resolve()),
            "ir": str(Path(ir_dir).resolve()),
            "labels": str(label_dir),
        },
        "protocol": {
            "box_format": "normalized_cxcywh",
            "input_size": [640, 640],
            "image_preprocessing": "PIL RGB conversion, bilinear resize to 640x640, float32 / 255",
            "label_order": "original file order",
            "max_objects": None,
            "allowed_class_ids": list(allowed_classes),
            "cache_name_namespace": "split__stem",
        },
        "summary": {
            "rgb_images": len(rgb),
            "ir_images": len(infrared),
            "union_stems": len(stems),
            "valid_pairs": len(entries),
            "excluded_pairs": len(excluded),
            "excluded_pair_reasons": dict(Counter(e["reason"] for e in excluded)),
            "valid_objects": sum(len(e["boxes_norm_cxcywh"]) for e in entries),
            "invalid_objects": invalid_count,
            "empty_valid_label_images": sum(not e["boxes_norm_cxcywh"] for e in entries),
        },
        "entries": entries,
        "excluded": excluded,
    }


def write_manifest(path: Path, manifest: dict, overwrite: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
