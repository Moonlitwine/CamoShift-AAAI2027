from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_file(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        header = stream.read(64)
    if not header:
        raise ValueError(f"Empty file: {path}")
    if header.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError(f"Git LFS pointer only, fetch the file contents: {path}")
    return path


def check_ops(device: str = "cpu") -> None:
    import torch
    from torchvision.ops import nms, roi_align

    box = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device)
    nms(box, torch.ones(1, device=device), 0.5)
    roi_align(torch.zeros(1, 1, 2, 2, device=device), [box], (1, 1))


def check_data(cfg: dict, split: str) -> str:
    from camoshift.data import build_dataloader

    dataset = build_dataloader(cfg, split=split, shuffle=False, num_workers=0).dataset
    if not len(dataset):
        raise ValueError(f"Empty split: {split}")
    dataset.verify_labels = True
    dataset[0]
    return f"{len(dataset)} pairs indexed, first pair read"


def check_como(root: str) -> None:
    from camoshift.models.como_victim import load_native_como_yolo

    load_native_como_yolo(root)
    importlib.import_module("mamba_ssm.modules.local_scan")


def check_lama(root: str) -> None:
    source = Path(root).expanduser().resolve()
    if not (source / "saicinpainting").is_dir():
        raise FileNotFoundError(source / "saicinpainting")
    sys.path.insert(0, str(source))
    try:
        trainers = importlib.import_module("saicinpainting.training.trainers")
        if source not in Path(trainers.__file__).resolve().parents:
            raise ImportError(f"Unexpected LaMa source: {trainers.__file__}")
        if not callable(getattr(trainers, "load_checkpoint", None)):
            raise TypeError("LaMa does not expose load_checkpoint")
    finally:
        sys.path.remove(str(source))


def check_lama_config(value: str) -> None:
    from omegaconf import OmegaConf

    settings = OmegaConf.load(check_file(value))
    for key in ("training_model", "visualizer"):
        if key not in settings:
            raise ValueError(f"Missing '{key}' in {value}")


def check_style(value: str) -> None:
    from PIL import Image

    with Image.open(check_file(value)) as image:
        image.verify()


def main() -> int:
    parser = argparse.ArgumentParser(description="Check dependencies and experiment inputs.")
    parser.add_argument(
        "--stage",
        choices=["core", "adapter", "train", "eval"],
        default="core",
        help="Check core imports, adapter fitting, full training or full evaluation",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Unified CamoShift checkpoint for eval")
    parser.add_argument("--split", choices=["train", "val", "test"], help="Evaluation split")
    parser.add_argument("--manifest", type=Path, help="Override the evaluation manifest")
    parser.add_argument("--cdupatch-dir", type=Path, help="CDUPatch gradient_images directory")
    args = parser.parse_args()
    if args.cdupatch_dir and args.stage != "adapter":
        parser.error("--cdupatch-dir applies to --stage adapter only")
    if args.stage != "eval" and (args.split or args.manifest or args.checkpoint):
        parser.error("--split, --manifest and --checkpoint apply to --stage eval only")

    failures = 0

    def check(label, action, *values):
        nonlocal failures
        try:
            result = action(*values)
        except Exception as exc:
            failures += 1
            message = str(exc).replace(str(ROOT) + "/", "")
            print(f"[FAIL] {label} — {type(exc).__name__}: {message}")
        else:
            detail = f" — {result}" if isinstance(result, (str, Path)) else ""
            print(f"[OK]   {label}{detail}")

    print(f"Python {sys.version.split()[0]} | stage {args.stage}")
    for module in (
        "yaml",
        "numpy",
        "PIL.Image",
        "cv2",
        "omegaconf",
        "tqdm",
        "torch",
        "torchvision",
        "kornia",
        "lpips",
        "torchmetrics.detection.mean_ap",
        "pycocotools.mask",
    ):
        check(module, importlib.import_module, module)
    if failures:
        print("Install requirements.txt and resolve the import errors before checking assets.")
        return 1
    check("torchvision CPU NMS and RoIAlign", check_ops)

    if args.stage != "core":
        import yaml

        try:
            cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
            if args.cdupatch_dir:
                from camoshift.data.cdupatch import check_gradients

                check("CDUPatch", check_gradients, args.cdupatch_dir.expanduser())
                splits = []
            elif args.stage == "eval":
                split = args.split or cfg["eval"].get("split", "test")
                if args.manifest:
                    cfg["data"].setdefault("manifests", {})[split] = str(args.manifest)
                splits = [split]
            else:
                splits = ["train", "val"] if args.stage == "adapter" else ["train"]
            for split in splits:
                check(f"data/{split}", check_data, cfg, split)

            if args.stage in ("train", "eval"):
                device = cfg["experiment"]["device"]
                check(f"configured device {device}", check_ops, device)
                check("victim.root and COMO imports", check_como, cfg["victim"]["root"])
                check("victim.weights_path", check_file, cfg["victim"]["weights_path"])
                check("adapter.weights_path", check_file, cfg["adapter"]["weights_path"])
                osdm = cfg["osdm"]
                check("osdm.lama_source and LaMa imports", check_lama, osdm["lama_source"])
                check("osdm.lama_config", check_lama_config, osdm["lama_config"])
                check("osdm.lama_weights", check_file, osdm["lama_weights"])
                if args.stage == "train":
                    check("patch.style_path", check_style, cfg["patch"]["style_path"])
                    init_patch = cfg["attack"].get("init_patch")
                    if init_patch is not None:
                        check("attack.init_patch", check_file, init_patch)
                elif args.checkpoint:
                    check("--checkpoint", check_file, args.checkpoint)
                else:
                    print("[FAIL] Supply --checkpoint for full evaluation.")
                    failures += 1
        except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
            print(f"[FAIL] {args.config} — {type(exc).__name__}: {exc}")
            failures += 1

    if failures:
        print(f"{failures} check(s) failed. See docs/SETUP.md.")
        return 1
    print("Checks passed. No model weights were loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
