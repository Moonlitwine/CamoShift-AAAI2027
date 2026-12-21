from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
import yaml
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camoshift.data import build_dataloader
from camoshift.eval import (
    ASRAccumulator,
    StealthAccumulator,
    class_aware_nms,
    save_comparison_panel,
)
from camoshift.eval.metrics import CropRegion, PaperMetrics
from camoshift.models import (
    InpaintBackgroundCache,
    RGB2IRAdapter,
    load_como_victim,
    unwrap_prediction_tensor,
)
from camoshift.modules import (
    MultiObjectSynthesis,
    OffsetGeneratorPerObject,
    PatchManager,
    assign_stride_to_bbox,
    bboxes_norm_to_xyxy_px,
    compute_bounded_shifts,
    compute_valid_mask,
    extract_scale_aware_roi_features,
)
from camoshift.modules.patch_manager import patch_bounds


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@torch.no_grad()
def _detect_como(victim, rgb, ir, *, conf, iou):
    output, _ = victim.run(rgb, ir)
    raw = unwrap_prediction_tensor(output)
    if raw.ndim != 3 or len(raw) != len(rgb):
        raise ValueError("Expected one batch of COMO predictions per input batch")
    return class_aware_nms(raw.float(), conf_thres=conf, iou_thres=iou)


def _paper_labels(dataset) -> None:
    for entry in dataset.entries:
        path = entry["label_path"]
        raw = path.read_bytes()
        if entry.get("label_sha256") and hashlib.sha256(raw).hexdigest() != entry["label_sha256"]:
            raise ValueError(f"Label changed since manifest creation: {path}")
        rows = [
            list(map(float, fields[:5]))
            for fields in map(str.split, raw.decode("utf-8-sig").splitlines())
            if len(fields) >= 5
        ]
        rows.sort(key=lambda row: row[3] * row[4], reverse=True)
        entry["boxes_norm_cxcywh"] = [row[1:] for row in rows[:50]]
        entry["class_ids"] = [int(row[0]) for row in rows[:50]]


def _patch_regions(
    manager: PatchManager,
    boxes_norm: torch.Tensor,
    num_objs: torch.Tensor,
    img_w: int,
    img_h: int,
) -> Iterator[CropRegion]:
    boxes = boxes_norm.detach().cpu()
    for i, count in enumerate(num_objs.tolist()):
        for box in boxes[i, :count]:
            bounds = patch_bounds(
                box,
                img_w,
                img_h,
                manager.scale_ratio,
                manager.placement_y_ratio,
                legacy_rounding=manager.legacy_rounding,
            )
            if bounds is not None:
                yield (i, *bounds)


def _check_patch(tensor: torch.Tensor, patch_size: int) -> None:
    if (
        not torch.is_tensor(tensor)
        or tensor.ndim not in (3, 4)
        or (tensor.ndim == 4 and tensor.shape[0] != 1)
        or tensor.shape[-3] not in (3, 4)
        or tuple(tensor.shape[-2:]) != (patch_size, patch_size)
    ):
        raise ValueError(f"Expected a single RGB(A) patch of size {patch_size}x{patch_size}")
    if not torch.isfinite(tensor).all():
        raise ValueError("Non-finite patch checkpoint")


def _load_generator_state(
    checkpoint: dict | None, generator_weights: Path | None
) -> dict[str, torch.Tensor]:
    if generator_weights is not None:
        source = torch.load(generator_weights, map_location="cpu", weights_only=True)
    else:
        source = checkpoint
    if not isinstance(source, dict):
        raise ValueError("Provide --checkpoint or --generator-weights with a trained OSDM head.")
    ablation = source.get("ablation")
    if ablation is None and isinstance(source.get("config"), dict):
        ablation = source["config"].get("ablation")
    if isinstance(ablation, dict) and ablation.get("use_osdm") is False:
        raise ValueError("OSDM was disabled during training. Supply a trained OSDM head.")
    state = source.get("generator_state_dict", source if generator_weights is not None else None)
    if not isinstance(state, dict) or not state:
        raise ValueError("Missing or empty OSDM generator state dictionary.")
    for key, tensor in state.items():
        if not torch.is_tensor(tensor) or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid OSDM generator tensor: {key}")
    return state


def _format_targets(
    boxes_xyxy: torch.Tensor,
    class_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    class_agnostic: bool,
) -> list[dict[str, torch.Tensor]]:
    targets = []
    for i in range(boxes_xyxy.shape[0]):
        idx = torch.where(valid_mask[i])[0]
        if idx.numel() == 0:
            targets.append(
                {
                    "boxes": torch.empty((0, 4), dtype=torch.float32),
                    "labels": torch.empty((0,), dtype=torch.int64),
                }
            )
        else:
            lbls = (
                torch.zeros(idx.numel(), dtype=torch.int64)
                if class_agnostic
                else class_ids[i, idx].detach().cpu().long()
            )
            targets.append(
                {
                    "boxes": boxes_xyxy[i, idx].detach().cpu().float(),
                    "labels": lbls,
                }
            )
    return targets


def _format_preds(
    dets: list[torch.Tensor],
    *,
    class_agnostic: bool,
) -> list[dict[str, torch.Tensor]]:
    preds = []
    for det in dets:
        if len(det) == 0:
            preds.append(
                {
                    "boxes": torch.empty((0, 4), dtype=torch.float32),
                    "scores": torch.empty((0,), dtype=torch.float32),
                    "labels": torch.empty((0,), dtype=torch.int64),
                }
            )
        else:
            det_cpu = det.detach().cpu()
            lbls = (
                torch.zeros(len(det_cpu), dtype=torch.int64)
                if class_agnostic
                else det_cpu[:, 5].long()
            )
            preds.append(
                {
                    "boxes": det_cpu[:, :4].float(),
                    "scores": det_cpu[:, 4].float(),
                    "labels": lbls,
                }
            )
    return preds


def _extract_map_dict(
    res: dict,
    class_names: dict[int, str] | None = None,
    res_ap50: dict | None = None,
) -> dict:
    summary = {
        "mAP50": float(res["map_50"].item()) * 100.0,
        "mAP75": float(res["map_75"].item()) * 100.0,
        "mAP50_95": float(res["map"].item()) * 100.0,
    }
    if any(value < 0 for value in summary.values()):
        raise ValueError("AP is undefined for this split. Check the annotation count.")
    if class_names is not None:
        src = None
        if res_ap50 is not None and "map_per_class" in res_ap50 and "classes" in res_ap50:
            src = (res_ap50["classes"], res_ap50["map_per_class"])
        elif "map_50_per_class" in res and "classes" in res:
            src = (res["classes"], res["map_50_per_class"])
        if src is not None:
            cls_tensor, ap_tensor = src
            if cls_tensor.dim() == 0:
                cls_list = [int(cls_tensor.item())]
                ap_list = [float(ap_tensor.item())]
            else:
                cls_list = [int(c) for c in cls_tensor.tolist()]
                ap_list = [float(a) for a in ap_tensor.tolist()]
            summary["per_class_AP50"] = {
                class_names.get(c, f"class_{c}"): ap * 100.0
                for c, ap in zip(cls_list, ap_list)
                if ap >= 0
            }
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CamoShift on DroneVehicle with COMO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Unified CamoShift checkpoint (.pth) containing patch_rgba and generator_state_dict",
    )
    parser.add_argument("--patch-weights", type=Path, default=None, help="Standalone patch .pth")
    parser.add_argument(
        "--generator-weights", type=Path, default=None, help="Standalone generator .pth"
    )
    parser.add_argument("--adapter-weights", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=["full", "patch_only", "osdm_only", "rgb_only"],
        default="full",
        help="Evaluation attack mode",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default=None)
    parser.add_argument(
        "--manifest", type=Path, help="Override the manifest for the selected split"
    )
    parser.add_argument(
        "--legacy-eval",
        "--paper-eval",
        dest="paper_eval",
        action="store_true",
        help="Use legacy scoring and patch-size rounding.",
    )
    parser.add_argument(
        "--strict-clean-conf",
        type=float,
        help="Clean confidence threshold for legacy Strict-ASR (default 0.25)",
    )
    parser.add_argument(
        "--strict-attacked-conf",
        type=float,
        help="Attacked confidence threshold for legacy Strict-ASR (default 0.50)",
    )
    parser.add_argument(
        "--background-input",
        choices=["patched", "original"],
        help="Override osdm.background_input for the LaMa input",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N images")
    parser.add_argument(
        "--alpha", type=float, default=None, help="Override OSDM alpha scale factor"
    )
    parser.add_argument(
        "--scale-ratio", type=float, default=None, help="Override patch.scale_ratio"
    )
    parser.add_argument("--no-stealth", action="store_true", help="Skip SSIM/LPIPS calculation")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs/eval_default")
    parser.add_argument("--save-vis", type=int, default=None)
    args = parser.parse_args(argv)
    for cutoff in (args.strict_clean_conf, args.strict_attacked_conf):
        if cutoff is None:
            continue
        if not args.paper_eval:
            parser.error("Separate Strict-ASR confidence thresholds require --legacy-eval")
        if not 0.01 < cutoff <= 1.0:
            parser.error("Legacy Strict-ASR confidence must exceed the NMS cutoff 0.01 and be <= 1")
    return args


def _evaluate(args: argparse.Namespace, output_dir: Path, progress: TextIO) -> dict:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu")

    ckpt = None
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict):
            raise ValueError("Use --patch-weights for a standalone patch tensor")

    if args.adapter_weights is not None:
        cfg["adapter"]["weights_path"] = str(args.adapter_weights)
    if args.alpha is not None:
        cfg["osdm"]["alpha"] = float(args.alpha)
    if args.scale_ratio is not None:
        cfg["patch"]["scale_ratio"] = float(args.scale_ratio)

    eval_cfg = cfg["eval"]
    split = str(args.split or eval_cfg.get("split", "test"))
    if args.manifest is not None:
        cfg["data"].setdefault("manifests", {})[split] = str(args.manifest.resolve(strict=True))
    if args.paper_eval:
        cfg["data"]["max_objects"] = 50
        cfg["patch"]["legacy_rounding"] = True
        if split == "test" and not cfg["data"].get("manifests", {}).get(split):
            bundled = PROJECT_ROOT / "manifests" / "test_legacy.json"
            if bundled.is_file():
                cfg["data"].setdefault("manifests", {})[split] = str(bundled)
    background_input = args.background_input or cfg["osdm"].get("background_input", "patched")
    if background_input not in ("patched", "original"):
        raise ValueError("osdm.background_input must be 'patched' or 'original'")
    batch_size = int(args.batch_size or eval_cfg.get("batch_size", 4))
    nms_conf = float(eval_cfg.get("nms_conf_thres", 0.01))
    nms_iou = float(eval_cfg.get("nms_iou_thres", 0.45))
    asr_confs = [float(x) for x in eval_cfg.get("asr_conf_thresholds", [0.25, 0.50])]
    asr_iou = float(eval_cfg.get("asr_iou_thres", 0.50))
    if args.paper_eval and (nms_conf, nms_iou, asr_iou) != (0.01, 0.45, 0.50):
        raise ValueError(
            "Legacy scoring expects NMS confidence 0.01, NMS IoU 0.45 and ASR IoU 0.50"
        )
    compute_stealth = (not args.no_stealth) and bool(eval_cfg.get("compute_stealth", True))
    save_vis_count = int(
        args.save_vis if args.save_vis is not None else eval_cfg.get("save_vis_count", 8)
    )

    use_patch = args.mode in ("full", "patch_only", "rgb_only")
    use_ir_adapter = args.mode in ("full", "patch_only")
    use_osdm = args.mode in ("full", "osdm_only")
    gen_state = _load_generator_state(ckpt, args.generator_weights) if use_osdm else None

    vis_dir = output_dir / "visuals"

    scoring = "legacy" if args.paper_eval else "standard"
    print(
        f"=== CamoShift | split={split} | mode={args.mode} | scoring={scoring} | device={device} ==="
    )

    victim = load_como_victim(cfg, device)
    img_size = int(cfg["data"].get("img_size", 640))
    roi_output_size = int(cfg["osdm"]["roi_output_size"])
    roi_dim, _ = victim.probe_roi_dim(roi_output_size, img_size=img_size, device=device)
    pyramid_strides = victim.pyramid_strides

    adapter = None
    if use_ir_adapter:
        adapter_path = resolve_path(cfg["adapter"]["weights_path"])
        adapter = RGB2IRAdapter(hidden_dim=int(cfg["adapter"]["hidden_dim"])).to(device)
        adapter.load_state_dict(
            torch.load(adapter_path, map_location=device, weights_only=True), strict=True
        )
        adapter.eval()

    patch_mgr = PatchManager(cfg["patch"], adapter, device=device)
    if use_patch:
        if args.patch_weights is not None:
            patch_tensor = torch.load(args.patch_weights, map_location="cpu", weights_only=True)
            if isinstance(patch_tensor, dict) and "patch_rgba" in patch_tensor:
                patch_tensor = patch_tensor["patch_rgba"]
        elif ckpt is not None and "patch_rgba" in ckpt:
            patch_tensor = ckpt["patch_rgba"]
        else:
            raise ValueError("Provide --checkpoint or --patch-weights when evaluating patch modes.")
        _check_patch(patch_tensor, int(cfg["patch"]["size"]))
        patch_mgr.load_patch_tensor(patch_tensor)

    use_input_norm = bool(cfg["osdm"].get("use_input_norm", False))
    if gen_state is not None:
        if ("input_norm.weight" in gen_state) != use_input_norm:
            raise ValueError(
                "Generator normalization differs from osdm.use_input_norm in the configuration."
            )
        first = gen_state.get("mlp.0.weight")
        if first is None or first.ndim != 2 or first.shape[1] != roi_dim:
            raise ValueError(f"Expected a trained ROI head with {roi_dim} input features")
    generator = OffsetGeneratorPerObject(
        roi_dim=roi_dim,
        hidden_dim=int(cfg["osdm"].get("hidden_dim", 128)),
        use_input_norm=use_input_norm,
    ).to(device)
    if gen_state is not None:
        generator.load_state_dict(gen_state, strict=True)
    generator.eval()

    synthesizer = MultiObjectSynthesis(
        img_size=(img_size, img_size),
        blur_kernel=int(cfg["osdm"]["blur_kernel"]),
        blur_sigma=float(cfg["osdm"]["blur_sigma"]),
    ).to(device)

    inpaint_cache = None
    if use_osdm:
        osdm_cfg = cfg["osdm"]
        inpaint_cache = InpaintBackgroundCache(
            device=device,
            lama_source=osdm_cfg["lama_source"],
            lama_config=osdm_cfg["lama_config"],
            lama_weights=osdm_cfg["lama_weights"],
            use_cache=(
                background_input == "original"
                and not args.paper_eval
                and bool(osdm_cfg.get("use_inpaint_cache", True))
            ),
            readonly_train_cache_dir=osdm_cfg.get("readonly_train_cache_dir"),
            local_cache_dir=resolve_path(osdm_cfg.get("local_cache_dir", "./runs/inpaint_cache")),
            save_on_miss=bool(osdm_cfg.get("save_cache_on_miss", False)),
        )

    dataloader = build_dataloader(
        cfg, split=split, batch_size=batch_size, shuffle=False, limit=args.limit
    )
    if args.paper_eval:
        _paper_labels(dataloader.dataset)
    print(f"Evaluating on {len(dataloader.dataset)} images ({len(dataloader)} batches) ...")

    stealth_acc = None
    if compute_stealth:
        import lpips

        stealth_acc = StealthAccumulator(lpips.LPIPS(net="vgg").to(device).eval())

    paper = None
    if args.paper_eval:
        paper = PaperMetrics(
            output_dir / "metrics_inputs.jsonl.gz",
            strict_clean_conf=args.strict_clean_conf,
            strict_attacked_conf=args.strict_attacked_conf,
        )
        primary_clean, primary_attacked = paper.thresholds[0]
        print(
            f"Primary Strict-ASR thresholds | clean={primary_clean} | attacked={primary_attacked}"
        )
    else:
        class_names = {int(k): str(v) for k, v in cfg["data"].get("class_names", {}).items()}
        map_clean_cls = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
        map_adv_cls = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
        map_clean_cls50 = MeanAveragePrecision(
            iou_type="bbox", iou_thresholds=[0.5], class_metrics=True
        )
        map_adv_cls50 = MeanAveragePrecision(
            iou_type="bbox", iou_thresholds=[0.5], class_metrics=True
        )
        map_clean_agn = MeanAveragePrecision(iou_type="bbox", class_metrics=False)
        map_adv_agn = MeanAveragePrecision(iou_type="bbox", class_metrics=False)

        asr_acc = ASRAccumulator(conf_thresholds=asr_confs, iou_thres=asr_iou)

    all_shift_l2: list[np.ndarray] = []
    shift_by_stride: dict[int, list[np.ndarray]] = {int(s): [] for s in pyramid_strides}
    saved_vis = 0

    try:
        with torch.no_grad():
            if use_patch:
                patch_rgb, patch_ir, patch_alpha = patch_mgr.get_patch_components(
                    use_ir_adapter=use_ir_adapter
                )
            else:
                patch_rgb = patch_ir = patch_alpha = None

            for batch in tqdm(
                dataloader, desc="Evaluating", file=progress, disable=None, leave=False
            ):
                imgs_ir, imgs_rgb, boxes_norm, class_ids, num_objs, names = batch
                imgs_ir = imgs_ir.to(device, non_blocking=True)
                imgs_rgb = imgs_rgb.to(device, non_blocking=True)
                boxes_norm = boxes_norm.to(device, non_blocking=True)
                class_ids = class_ids.to(device, non_blocking=True)
                num_objs = num_objs.to(device, non_blocking=True)

                img_h, img_w = int(imgs_ir.shape[-2]), int(imgs_ir.shape[-1])
                valid_mask = compute_valid_mask(boxes_norm, num_objs, img_w, img_h)
                boxes_xyxy = bboxes_norm_to_xyxy_px(boxes_norm, img_w, img_h)

                clean_dets = _detect_como(victim, imgs_rgb, imgs_ir, conf=nms_conf, iou=nms_iou)

                if use_patch:
                    adv_rgb = patch_mgr.apply_patch(
                        imgs_rgb, boxes_norm, num_objs, patch_rgb, patch_alpha
                    )
                    if use_ir_adapter and patch_ir is not None:
                        ir_patched = patch_mgr.apply_patch(
                            imgs_ir, boxes_norm, num_objs, patch_ir, patch_alpha
                        )
                    else:
                        ir_patched = imgs_ir
                else:
                    adv_rgb = imgs_rgb
                    ir_patched = imgs_ir

                shifts_px = torch.zeros((*boxes_norm.shape[:2], 2), device=device)
                if use_osdm and valid_mask.any():
                    object_strides = assign_stride_to_bbox(
                        boxes_norm,
                        img_w,
                        img_h,
                        kappa=float(cfg["osdm"]["kappa"]),
                        pyramid_strides=pyramid_strides,
                    )
                    _, aligned_feats = victim.run(adv_rgb, ir_patched)
                    roi_feats = extract_scale_aware_roi_features(
                        aligned_feats["infrared"],
                        boxes_xyxy,
                        valid_mask,
                        object_strides,
                        (img_h, img_w),
                        output_size=roi_output_size,
                        expected_strides=pyramid_strides,
                    )
                    raw_offsets = generator(roi_feats)
                    shifts_px = compute_bounded_shifts(
                        raw_offsets,
                        object_strides,
                        valid_mask,
                        alpha=float(cfg["osdm"]["alpha"]),
                    )
                    inpainted_bg = inpaint_cache.get_batch(
                        names,
                        ir_patched if background_input == "patched" else imgs_ir,
                        union_mask_fn=lambda: synthesizer.create_union_mask(boxes_norm, num_objs),
                    )
                    adv_ir, _, _ = synthesizer(
                        ir_patched, inpainted_bg, boxes_norm, num_objs, shifts_px
                    )

                    l2_vals = shifts_px.norm(dim=-1)[valid_mask].cpu().numpy()
                    all_shift_l2.append(l2_vals)
                    stride_vals = object_strides[valid_mask].cpu().numpy()
                    for s in shift_by_stride:
                        mask_s = np.isclose(stride_vals, float(s))
                        if mask_s.any():
                            shift_by_stride[s].append(l2_vals[mask_s])
                else:
                    adv_ir = ir_patched

                shifted_boxes = boxes_xyxy + shifts_px.repeat(1, 1, 2)

                adv_dets = _detect_como(victim, adv_rgb, adv_ir, conf=nms_conf, iou=nms_iou)
                victim.clear_captured()

                if paper is not None:
                    paper.update(
                        names,
                        clean_dets,
                        adv_dets,
                        boxes_xyxy,
                        shifted_boxes,
                        class_ids,
                        num_objs,
                        valid_mask,
                    )
                else:
                    clean_preds_cls = _format_preds(clean_dets, class_agnostic=False)
                    adv_preds_cls = _format_preds(adv_dets, class_agnostic=False)
                    targets_cls = _format_targets(
                        boxes_xyxy, class_ids, valid_mask, class_agnostic=False
                    )
                    map_clean_cls.update(clean_preds_cls, targets_cls)
                    map_adv_cls.update(adv_preds_cls, targets_cls)
                    map_clean_cls50.update(clean_preds_cls, targets_cls)
                    map_adv_cls50.update(adv_preds_cls, targets_cls)
                    map_clean_agn.update(
                        _format_preds(clean_dets, class_agnostic=True),
                        _format_targets(boxes_xyxy, class_ids, valid_mask, class_agnostic=True),
                    )
                    map_adv_agn.update(
                        _format_preds(adv_dets, class_agnostic=True),
                        _format_targets(boxes_xyxy, class_ids, valid_mask, class_agnostic=True),
                    )

                    asr_acc.update(
                        clean_dets, adv_dets, boxes_xyxy, class_ids, shifted_boxes, valid_mask
                    )

                if stealth_acc is not None:
                    regions = (
                        _patch_regions(patch_mgr, boxes_norm, num_objs, img_w, img_h)
                        if use_patch
                        else ()
                    )
                    stealth_acc.update(
                        imgs_rgb, adv_rgb, boxes_xyxy, valid_mask, patch_regions=regions
                    )

                if saved_vis < save_vis_count:
                    vis_conf = (
                        primary_attacked
                        if paper
                        else (0.50 if 0.50 in asr_confs else asr_confs[-1])
                    )
                    for i in range(imgs_rgb.shape[0]):
                        if saved_vis >= save_vis_count:
                            break
                        v_idx = torch.where(valid_mask[i])[0]
                        save_comparison_panel(
                            clean_rgb=imgs_rgb[i],
                            clean_ir=imgs_ir[i],
                            adv_rgb=adv_rgb[i],
                            adv_ir=adv_ir[i],
                            clean_dets=clean_dets[i],
                            adv_dets=adv_dets[i],
                            gt_boxes=boxes_xyxy[i, v_idx],
                            shifted_boxes=shifted_boxes[i, v_idx],
                            save_path=vis_dir / f"{names[i]}.jpg",
                            conf_thres=vis_conf,
                            clean_conf_thres=primary_clean if paper else vis_conf,
                        )
                        saved_vis += 1
    finally:
        victim.close()
        if paper is not None:
            paper.close()

    shift_summary = {}
    if all_shift_l2:
        cat_l2 = np.concatenate(all_shift_l2)
        shift_summary = {
            "num_objects": int(cat_l2.size),
            "mean_l2_px": float(cat_l2.mean()),
            "median_l2_px": float(np.median(cat_l2)),
            "p95_l2_px": float(np.percentile(cat_l2, 95)),
            "max_l2_px": float(cat_l2.max()),
            "by_stride": {
                str(s): {
                    "count": int(np.concatenate(vals).size),
                    "mean_l2_px": float(np.concatenate(vals).mean()),
                }
                for s, vals in shift_by_stride.items()
                if vals
            },
        }

    results = {
        "split": split,
        "source_detector": "COMO",
        "target_detector": "COMO",
        "target_interface": "native",
        "mode": args.mode,
        "num_images": len(dataloader.dataset),
        "checkpoint": args.checkpoint.name if args.checkpoint else None,
        "patch_weights": args.patch_weights.name if args.patch_weights else None,
        "generator_weights": args.generator_weights.name if args.generator_weights else None,
        "patch_scale_ratio": float(cfg["patch"]["scale_ratio"]),
        "patch_placement_y_ratio": patch_mgr.placement_y_ratio,
        "legacy_rounding": patch_mgr.legacy_rounding,
        "osdm_alpha": float(cfg["osdm"]["alpha"]),
        "background_input": background_input,
        "manifest_sha256": dataloader.dataset.manifest_sha256,
        "nms_conf": nms_conf,
        "nms_iou": nms_iou,
        "strict_iou": asr_iou,
        "roi_dim": roi_dim,
        "adapter_weights": adapter_path.name if use_ir_adapter else None,
        "stealth": stealth_acc.compute() if stealth_acc is not None else None,
        "shifts": shift_summary,
    }
    if stealth_acc is not None:
        results["stealth_protocol"] = {
            "patch_region": "One RGB crop per pasted rectangle in the final composite, including overlaps",
            "gt_box": "Diagnostic per valid clipped GT box at least two pixels wide and high",
            "patched_object_region": "Deprecated alias for gt_box",
            "full_image": "Diagnostic per RGB image at detector input resolution",
            "crop_side_px": stealth_acc.crop_eval_size,
            "crop_resize": "bilinear with align_corners=False",
            "ssim_window_px": 11,
            "lpips_backbone": "vgg",
        }

    if paper is not None:
        print("Computing merged AP50 on the complete CPU prediction set ...", flush=True)
        results.update(paper.compute())
        if results["counts"]["images"] != results["num_images"]:
            raise RuntimeError("The recorded count does not match the selected image count")
        results["protocol"] = {
            "name": "legacy",
            "scoring": "class-aware NMS, then merged labels, original GT for AP50",
            "gt": "first 50 rows by descending area, stable, including zero-area rows",
            "strict_match": "Both original and shifted positions missed for a clean hit. "
            "Each GT is matched independently using inclusive IoU and confidence cutoffs.",
            "strict_clean_conf": primary_clean,
            "strict_attacked_conf": primary_attacked,
            "input_size": img_size,
            "batch_size": batch_size,
            "osdm_alpha": float(cfg["osdm"]["alpha"]),
            "cache_enabled": False,
        }
        results["metrics_inputs"] = "metrics_inputs.jsonl.gz"
    else:
        results.update(
            {
                "protocol": {
                    "name": "standard",
                    "scoring": "class-aware NMS, then class-aware and merged-class AP and ASR",
                    "gt": "valid rasterized objects",
                    "max_objects": cfg["data"].get("max_objects"),
                    "asr_conf_thresholds": asr_confs,
                    "strict_match": "Same confidence cutoff for clean and attacked detections. "
                    "A clean hit must be missed at both original and shifted positions.",
                    "input_size": img_size,
                    "batch_size": batch_size,
                },
                "detection_class_aware": {
                    "clean": _extract_map_dict(
                        map_clean_cls.compute(), class_names, map_clean_cls50.compute()
                    ),
                    "attacked": _extract_map_dict(
                        map_adv_cls.compute(), class_names, map_adv_cls50.compute()
                    ),
                },
                "detection_class_agnostic": {
                    "clean": _extract_map_dict(map_clean_agn.compute()),
                    "attacked": _extract_map_dict(map_adv_agn.compute()),
                },
                "asr": asr_acc.compute(),
            }
        )

    out_json = output_dir / "eval_results.json"
    out_json.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    return results


def _format_summary(results: dict) -> str:
    if results["protocol"]["name"] == "legacy":
        metrics = results["metrics"]
        clean = metrics["clean_map50_pct"]
        attacked = metrics["attacked_map50_pct"]
        strict = metrics["strict_asr_pct"]
    else:
        detection = results["detection_class_agnostic"]
        clean = detection["clean"]["mAP50"]
        attacked = detection["attacked"]["mAP50"]
        series = results["asr"]["class_agnostic"]
        primary = series.get("conf_0.50") or next(reversed(series.values()), {})
        strict = primary.get("strict_asr_percent")

    def value(number: float | None, unit: str = "%") -> str:
        return f"{number:6.2f}{unit}" if number is not None else " N/A"

    header = "========== CamoShift Evaluation =========="
    return "\n".join(
        [
            header,
            "Dataset       DroneVehicle",
            f"Detector      {results['target_detector']}",
            f"Images        {results['num_images']}",
            "",
            f"Clean mAP50      {value(clean)}",
            f"Attacked mAP50   {value(attacked)}",
            f"Strict-ASR       {value(strict)}",
            f"Mean Shift       {value(results['shifts'].get('mean_l2_px'), ' px')}",
            "=" * len(header),
        ]
    )


def main() -> None:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress = sys.stderr
    with (
        (output_dir / "evaluation.log").open("a", encoding="utf-8", buffering=1) as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        results = _evaluate(args, output_dir, progress)
    print(_format_summary(results))


if __name__ == "__main__":
    main()
