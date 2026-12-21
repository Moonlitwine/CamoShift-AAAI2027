from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camoshift.data.paired_manifest import build_manifest, write_manifest


def main():
    parser = argparse.ArgumentParser(
        description="Build manifests for paired visible and infrared images."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val", "test"], help="Splits to index"
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "manifests")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_root = Path(cfg["data"]["root"]).expanduser().resolve()
    allowed_classes = tuple(int(c) for c in cfg["data"].get("allowed_classes", [0, 1, 2, 3, 4]))

    for split in args.splits:
        print(f"Building manifest for split='{split}' from {data_root} ...")
        manifest = build_manifest(
            rgb_dir=data_root / "visible" / split,
            ir_dir=data_root / "infrared" / split,
            label_dir=data_root / "labels" / split,
            split=split,
            workers=args.workers,
            allowed_classes=allowed_classes,
        )
        out_path = args.output_dir / f"{split}.json"
        write_manifest(out_path, manifest, overwrite=args.overwrite)
        print(
            json.dumps(
                {"split": split, "output": str(out_path), "summary": manifest["summary"]}, indent=2
            )
        )


if __name__ == "__main__":
    main()
