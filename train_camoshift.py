from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from typing import TextIO

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import lpips
import numpy as np
import torch
import torch.optim as optim
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camoshift.data import build_dataloader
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
    SCMLossComputer,
    SynchronizedEOT,
    assign_stride_to_bbox,
    bboxes_norm_to_xyxy_px,
    compute_bounded_shifts,
    compute_haradv_loss,
    compute_valid_mask,
    extract_host_object_crops,
    extract_scale_aware_roi_features,
    gather_anchor_conf_for_boxes,
    osdm_offset_regularization,
    selected_region_disagreement,
    selected_union_flatten_loss,
)

ABLATION_PRESETS = {
    "full": {
        "use_ir_adapter": True,
        "use_camouflage": True,
        "use_osdm": True,
        "use_haradv": True,
    },
    "no_haradv": {
        "use_ir_adapter": True,
        "use_camouflage": True,
        "use_osdm": True,
        "use_haradv": False,
    },
    "scm_only": {
        "use_ir_adapter": True,
        "use_camouflage": True,
        "use_osdm": False,
        "use_haradv": False,
    },
    "ir_ada_only": {
        "use_ir_adapter": True,
        "use_camouflage": False,
        "use_osdm": False,
        "use_haradv": False,
    },
    "rgb_only": {
        "use_ir_adapter": False,
        "use_camouflage": False,
        "use_osdm": False,
        "use_haradv": False,
    },
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _mean_valid(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    if valid_mask.any():
        return values[valid_mask].mean()
    return values.new_zeros(())


def anchor_options(loss: dict, *, aligned: bool) -> dict:
    iou = loss.get("anchor_iou_thres", 0.0)
    topk = loss.get("anchor_topk", 0)
    if aligned:
        iou = loss.get("scm_anchor_iou_thres", iou)
        topk = loss.get("scm_anchor_topk", topk)
    return {
        "target_class_mode": loss.get("target_class_mode", "gt"),
        "reduce": loss.get("anchor_reduce", "mean"),
        "iou_thres": float(iou),
        "topk": int(topk),
    }


def save_patch_previews(
    patch_mgr: PatchManager, use_ir_adapter: bool, vis_dir: Path, tag: str
) -> None:
    vis_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        rgb, ir, _ = patch_mgr.get_patch_components(use_ir_adapter=use_ir_adapter)
        rgb_np = (rgb[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(rgb_np).save(vis_dir / f"patch_rgb_{tag}.png")
        if ir is not None:
            ir_np = (ir[0, 0].detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
            Image.fromarray(ir_np, mode="L").save(vis_dir / f"patch_ir_{tag}.png")


def apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = deepcopy(cfg)
    if sum(x is not None for x in (args.resume, args.init_patch, args.init_weights)) > 1:
        raise ValueError("Choose one initialization option")
    if args.resume is not None or args.init_weights is not None:
        cfg["attack"]["init_patch"] = None
    elif args.init_patch is not None:
        cfg["attack"]["init_patch"] = str(args.init_patch)
    if args.ablation_preset is not None:
        cfg["ablation"].update(ABLATION_PRESETS[args.ablation_preset])
    if args.no_ir_adapter:
        cfg["ablation"]["use_ir_adapter"] = False
    if args.no_camouflage:
        cfg["ablation"]["use_camouflage"] = False
    if args.no_osdm:
        cfg["ablation"]["use_osdm"] = False
    if args.no_haradv:
        cfg["ablation"]["use_haradv"] = False

    if args.style_path is not None:
        cfg["patch"]["style_path"] = str(args.style_path)
    if args.adapter_weights is not None:
        cfg["adapter"]["weights_path"] = str(args.adapter_weights)
    if args.save_dir is not None:
        cfg["attack"]["save_dir"] = str(args.save_dir)
    if args.epochs is not None:
        cfg["attack"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["attack"]["batch_size"] = int(args.batch_size)
    if args.scale_ratio is not None:
        cfg["patch"]["scale_ratio"] = float(args.scale_ratio)
    if args.patch_lr is not None:
        cfg["attack"]["patch_lr"] = float(args.patch_lr)
    if args.offset_lr is not None:
        cfg["attack"]["offset_lr"] = float(args.offset_lr)
    if args.gram_norm is not None:
        cfg["loss"]["gram_norm"] = str(args.gram_norm)
    if args.anchor_reduce is not None:
        cfg["loss"]["anchor_reduce"] = str(args.anchor_reduce)
    if args.no_input_norm:
        cfg["osdm"]["use_input_norm"] = False
    if args.no_inpaint_cache:
        cfg["osdm"]["use_inpaint_cache"] = False
    if args.learnable_alpha:
        cfg["patch"]["fixed_alpha"] = False
    if int(cfg["attack"]["epochs"]) <= 0 or int(cfg["attack"]["batch_size"]) <= 0:
        raise ValueError("Training epochs and batch size must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    return cfg


def training_state(
    patch_mgr: PatchManager,
    optimizer: optim.Adam,
    generator: OffsetGeneratorPerObject | None,
) -> dict:
    state = {
        "patch_rgba": patch_mgr.export_rgba(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if generator is not None:
        state["generator_state_dict"] = {
            k: v.detach().cpu() for k, v in generator.state_dict().items()
        }
    return state


def validate_checkpoint(ckpt: dict, cfg: dict, *, resume: bool) -> None:
    if not isinstance(ckpt, dict):
        raise ValueError("Expected a CamoShift checkpoint. Use --init-patch for a patch tensor.")
    size = int(cfg["patch"]["size"])
    rgba = ckpt.get("patch_rgba")
    if not torch.is_tensor(rgba) or rgba.shape != (1, 4, size, size):
        raise ValueError(f"Expected patch_rgba with shape (1, 4, {size}, {size})")
    if not torch.isfinite(rgba).all():
        raise ValueError("Non-finite patch_rgba")
    flags = ckpt.get("ablation")
    if flags is None and isinstance(ckpt.get("config"), dict):
        flags = ckpt["config"].get("ablation")
    if flags is None:
        flags = {}
    if not isinstance(flags, dict):
        raise ValueError("Invalid checkpoint ablation settings")
    if cfg["ablation"]["use_osdm"]:
        head = ckpt.get("generator_state_dict")
        if flags.get("use_osdm") is False or not isinstance(head, dict) or not head:
            raise ValueError(
                "Missing trained generator_state_dict. Use --init-patch for a fresh head."
            )
        for key, tensor in head.items():
            if not torch.is_tensor(tensor) or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid OSDM generator tensor: {key}")
    if not resume:
        return
    if any(k in flags and flags[k] != v for k, v in cfg["ablation"].items()):
        raise ValueError("Resume requires the original ablation settings")
    for key in ("epoch", "global_step"):
        if type(ckpt.get(key)) is not int or ckpt[key] <= 0:
            raise ValueError(f"Resume requires a positive {key}")
    if ckpt["epoch"] >= int(cfg["attack"]["epochs"]):
        raise ValueError("The total epoch count must exceed the resumed epoch")
    saved = ckpt.get("optimizer_state_dict")
    if not isinstance(saved, dict) or not saved.get("state") or not saved.get("param_groups"):
        raise ValueError(
            "Resume requires optimizer_state_dict. Use --init-weights for a fresh Adam."
        )
    for group in saved["param_groups"]:
        for param_id in group["params"]:
            state = saved["state"].get(param_id, {})
            if not {"step", "exp_avg", "exp_avg_sq"}.issubset(state):
                raise ValueError("Incomplete Adam state. Use --init-weights for a fresh Adam.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the CamoShift patch and offset head.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--ablation-preset", choices=sorted(ABLATION_PRESETS.keys()), default=None)
    parser.add_argument("--no-ir-adapter", action="store_true")
    parser.add_argument("--no-camouflage", action="store_true")
    parser.add_argument("--no-osdm", action="store_true")
    parser.add_argument("--no-haradv", action="store_true")
    parser.add_argument("--style-path", type=Path, default=None)
    parser.add_argument("--adapter-weights", type=Path, default=None)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--scale-ratio",
        type=float,
        default=None,
        help="Override patch.scale_ratio (fraction of min(w, h))",
    )
    parser.add_argument("--patch-lr", type=float, default=None)
    parser.add_argument("--offset-lr", type=float, default=None)
    parser.add_argument("--gram-norm", choices=["chw", "hw", "none"], default=None)
    parser.add_argument("--anchor-reduce", choices=["mean", "max"], default=None)
    parser.add_argument("--no-input-norm", action="store_true")
    parser.add_argument("--no-inpaint-cache", action="store_true")
    parser.add_argument("--learnable-alpha", action="store_true")
    parser.add_argument(
        "--init-patch",
        type=Path,
        default=None,
        help="Warm-start patch weights from standalone patch .pth tensor or checkpoint dict",
    )
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Import RGBA + ROI head only, keep new optimizer, epoch and config",
    )
    parser.add_argument(
        "--resume", type=Path, default=None, help="Resume from saved checkpoint .pth"
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Stop each epoch after N steps")
    parser.add_argument("--limit-samples", type=int, default=None, help="Limit dataset size")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = apply_cli_overrides(base_cfg, args)
    save_dir = resolve_path(cfg["attack"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    progress = sys.stderr
    with (
        (save_dir / "training.log").open("a", encoding="utf-8", buffering=1) as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        checkpoint, metrics = _train(args, cfg, save_dir, progress)

    summary = f"CamoShift training complete | Loss {metrics['total']:.4f}"
    if cfg["ablation"]["use_osdm"]:
        summary += f" | Mean shift {metrics['shift_l2']:.2f} px"
    print(summary)
    print(f"Saved to {os.path.relpath(checkpoint)}")


def _train(
    args: argparse.Namespace, cfg: dict, save_dir: Path, progress: TextIO
) -> tuple[Path, dict[str, float]]:
    init_patch = cfg["attack"].get("init_patch")
    init_patch_path = resolve_path(init_patch) if init_patch is not None else None
    if init_patch_path is not None and not init_patch_path.is_file():
        raise FileNotFoundError(f"Initial patch weights not found: {init_patch_path}")
    bg_input = cfg["osdm"].get("background_input", "patched")
    if bg_input not in {"patched", "original"}:
        raise ValueError("Unknown background source")
    if bg_input == "patched" and cfg["osdm"].get("use_inpaint_cache", False):
        raise ValueError("Training on patched IR requires fresh backgrounds")

    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed)
    device = torch.device(cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu")

    ablation = cfg["ablation"]
    use_ir_adapter = bool(ablation["use_ir_adapter"])
    use_camouflage = bool(ablation["use_camouflage"])
    use_osdm = bool(ablation["use_osdm"])
    use_haradv = bool(ablation["use_haradv"])

    resume_ckpt = None
    if args.resume is not None:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        validate_checkpoint(resume_ckpt, cfg, resume=True)
        if use_osdm:
            cfg["osdm"]["use_input_norm"] = (
                "input_norm.weight" in resume_ckpt["generator_state_dict"]
            )

    ckpt_dir = save_dir / "checkpoints"
    vis_dir = save_dir / "visuals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== CamoShift Training on {device} ===")
    print(
        f"Ablation flags: IR-Ada={use_ir_adapter}, Camo={use_camouflage}, "
        f"OSDM={use_osdm}, HarAdv={use_haradv}"
    )
    print(f"Output dir: {save_dir}")

    adapter = None
    if use_ir_adapter:
        adapter_path = resolve_path(cfg["adapter"]["weights_path"])
        if not adapter_path.is_file():
            raise FileNotFoundError(f"Adapter weights not found: {adapter_path}")
        adapter = RGB2IRAdapter(hidden_dim=int(cfg["adapter"]["hidden_dim"])).to(device)
        adapter.load_state_dict(
            torch.load(adapter_path, map_location=device, weights_only=True), strict=True
        )
        adapter.eval()
        for p in adapter.parameters():
            p.requires_grad_(False)
        print(f"Loaded RGB-IR adapter from {adapter_path}")

    victim = load_como_victim(cfg, device)
    img_size = int(cfg["data"].get("img_size", 640))
    roi_output_size = int(cfg["osdm"]["roi_output_size"])
    roi_dim, feat_shapes = victim.probe_roi_dim(roi_output_size, img_size=img_size, device=device)
    print(f"Loaded COMO victim | roi_dim={roi_dim} | pyramid shapes={feat_shapes['infrared']}")

    seed_everything(seed)
    patch_mgr = PatchManager(cfg["patch"], adapter, device=device)
    if init_patch_path is not None:
        raw_patch = torch.load(init_patch_path, map_location="cpu", weights_only=True)
        if isinstance(raw_patch, dict) and "patch_rgba" in raw_patch:
            raw_patch = raw_patch["patch_rgba"]
        patch_mgr.load_patch_tensor(raw_patch)
        save_patch_previews(patch_mgr, use_ir_adapter, vis_dir, "init")
        print(
            f"Warm-started patch from {init_patch_path} | shape={tuple(raw_patch.shape)} "
            f"| scale_ratio={cfg['patch']['scale_ratio']} | patch_lr={cfg['attack']['patch_lr']}"
        )
    eot = SynchronizedEOT(cfg.get("eot", {})).to(device)

    use_input_norm = bool(cfg["osdm"].get("use_input_norm", True))
    generator = OffsetGeneratorPerObject(
        roi_dim=roi_dim,
        hidden_dim=int(cfg["osdm"].get("hidden_dim", 128)),
        use_input_norm=use_input_norm,
    ).to(device)
    print(
        f"OSDM OffsetGeneratorPerObject | use_input_norm={use_input_norm} "
        f"| anchor_reduce={cfg['loss'].get('anchor_reduce', 'mean')}"
    )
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
            use_cache=bool(osdm_cfg.get("use_inpaint_cache", False)),
            readonly_train_cache_dir=osdm_cfg.get("readonly_train_cache_dir"),
            local_cache_dir=resolve_path(osdm_cfg.get("local_cache_dir", "./runs/inpaint_cache")),
            save_on_miss=bool(osdm_cfg.get("save_cache_on_miss", False)),
        )
    else:
        for p in generator.parameters():
            p.requires_grad_(False)

    style_path = resolve_path(cfg["patch"]["style_path"])
    if not style_path.is_file():
        raise FileNotFoundError(f"Style image not found: {style_path}")
    with Image.open(style_path) as im:
        style_tensor = transforms.ToTensor()(im.convert("RGB")).unsqueeze(0).to(device)

    loss_cfg = cfg["loss"]
    scm_options = anchor_options(loss_cfg, aligned=True)
    osdm_options = anchor_options(loss_cfg, aligned=False)
    lpips_model = None
    if use_camouflage and float(loss_cfg.get("lambda_lpips", 1.0)) > 0.0:
        lpips_model = lpips.LPIPS(net="vgg").to(device).eval()
        for p in lpips_model.parameters():
            p.requires_grad_(False)

    scm_computer = SCMLossComputer(
        style_tensor=style_tensor,
        device=device,
        lpips_model=lpips_model,
        gram_norm=str(loss_cfg.get("gram_norm", "chw")),
        host_chunk=int(cfg["attack"].get("host_chunk", 4)),
    )

    param_groups = [
        {"params": patch_mgr.trainable_parameters(), "lr": float(cfg["attack"]["patch_lr"])}
    ]
    if use_osdm:
        param_groups.append(
            {"params": list(generator.parameters()), "lr": float(cfg["attack"]["offset_lr"])}
        )
    optimizer = optim.Adam(param_groups)

    start_epoch = 0
    global_step = 0
    if resume_ckpt is not None:
        patch_mgr.load_patch_tensor(resume_ckpt["patch_rgba"])
        if use_osdm:
            generator.load_state_dict(resume_ckpt["generator_state_dict"], strict=True)
        saved_groups = resume_ckpt["optimizer_state_dict"]["param_groups"]
        if len(saved_groups[0]["params"]) != len(optimizer.param_groups[0]["params"]):
            raise ValueError(
                "Patch mask training differs from the saved optimizer. Resume with the "
                "original patch.fixed_alpha setting or start a fresh run with --init-weights."
            )
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        start_epoch = resume_ckpt["epoch"]
        global_step = resume_ckpt["global_step"]
        print(f"Resumed from {args.resume} (start_epoch={start_epoch}, global_step={global_step})")

    if args.init_weights is not None:
        init = torch.load(resolve_path(args.init_weights), map_location="cpu", weights_only=True)
        validate_checkpoint(init, cfg, resume=False)
        if init.get("roi_dim") != roi_dim:
            raise ValueError(
                "Incompatible input dimensions. Check the patch size, ROI resolution and source backbone."
            )
        patch_mgr.load_patch_tensor(init["patch_rgba"])
        if use_osdm:
            generator.load_state_dict(init["generator_state_dict"], strict=True)
        print(
            f"Imported model weights only from {args.init_weights}. New Adam learning rates: {[g['lr'] for g in optimizer.param_groups]}"
        )
    for key, group in zip(("patch_lr", "offset_lr"), optimizer.param_groups):
        cfg["attack"][key] = float(group["lr"])
        print(f"Adam {key}={group['lr']}")
    (save_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    dataloader = build_dataloader(
        cfg,
        split="train",
        batch_size=int(cfg["attack"]["batch_size"]),
        shuffle=True,
        limit=args.limit_samples,
    )
    print(f"Training samples: {len(dataloader.dataset)} | batches/epoch: {len(dataloader)}")

    epochs = int(cfg["attack"]["epochs"])
    grad_clip = float(cfg["attack"].get("gradient_clip_norm", 1.0))
    log_interval = int(cfg["attack"].get("log_interval", 50))
    metrics_path = save_dir / "metrics.jsonl"
    pyramid_strides = victim.pyramid_strides

    try:
        for epoch in range(start_epoch, epochs):
            t_epoch = time.time()
            generator.train(use_osdm)
            epoch_sums: dict[str, float] = {}
            epoch_steps = 0

            pbar = tqdm(
                enumerate(dataloader),
                total=min(len(dataloader), args.max_steps) if args.max_steps else len(dataloader),
                desc=f"Epoch {epoch + 1}/{epochs}",
                file=progress,
                dynamic_ncols=True,
                disable=None,
                leave=False,
            )
            for step, batch in pbar:
                if args.max_steps is not None and step >= args.max_steps:
                    break

                imgs_ir, imgs_rgb, boxes_norm, class_ids, num_objs, names = batch
                imgs_ir = imgs_ir.to(device, non_blocking=True)
                imgs_rgb = imgs_rgb.to(device, non_blocking=True)
                boxes_norm = boxes_norm.to(device, non_blocking=True)
                class_ids = class_ids.to(device, non_blocking=True)
                num_objs = num_objs.to(device, non_blocking=True)

                if not (num_objs > 0).any():
                    continue

                optimizer.zero_grad(set_to_none=True)

                patch_rgb, patch_ir, patch_alpha = patch_mgr.get_patch_components(
                    use_ir_adapter=use_ir_adapter
                )
                patch_rgb_hat, patch_ir_hat, patch_alpha_hat = eot(patch_rgb, patch_ir, patch_alpha)

                adv_rgb_aligned = patch_mgr.apply_patch(
                    imgs_rgb, boxes_norm, num_objs, patch_rgb_hat, patch_alpha_hat
                )
                if use_ir_adapter and patch_ir_hat is not None:
                    patched_ir_aligned = patch_mgr.apply_patch(
                        imgs_ir, boxes_norm, num_objs, patch_ir_hat, patch_alpha_hat
                    )
                else:
                    patched_ir_aligned = imgs_ir

                img_h, img_w = int(imgs_ir.shape[-2]), int(imgs_ir.shape[-1])
                valid_mask = compute_valid_mask(boxes_norm, num_objs, img_w, img_h)
                if not valid_mask.any():
                    continue
                boxes_xyxy_px = bboxes_norm_to_xyxy_px(boxes_norm, img_w, img_h)
                object_strides = assign_stride_to_bbox(
                    boxes_norm,
                    img_w,
                    img_h,
                    kappa=float(cfg["osdm"]["kappa"]),
                    pyramid_strides=pyramid_strides,
                )

                aligned_raw, aligned_feats = victim.run(adv_rgb_aligned, patched_ir_aligned)
                aligned_pred = unwrap_prediction_tensor(aligned_raw)
                aligned_conf = gather_anchor_conf_for_boxes(
                    aligned_pred,
                    boxes_xyxy_px,
                    valid_mask,
                    class_ids=class_ids,
                    **scm_options,
                )
                scm_attack = _mean_valid(aligned_conf, valid_mask)

                zero = patch_rgb_hat.new_zeros(())
                osdm_det = zero
                loss_dis = zero
                loss_flat = zero
                osdm_attack = zero
                osdm_cost = zero
                mean_shift_l2 = 0.0

                if use_osdm:
                    roi_feats = extract_scale_aware_roi_features(
                        aligned_feats["infrared"],
                        boxes_xyxy_px,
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
                        patched_ir_aligned if bg_input == "patched" else imgs_ir,
                        union_mask_fn=lambda: synthesizer.create_union_mask(boxes_norm, num_objs),
                    )
                    adv_ir_shifted, valid_mask, _ = synthesizer(
                        patched_ir_aligned, inpainted_bg, boxes_norm, num_objs, shifts_px
                    )

                    final_raw, final_feats = victim.run(adv_rgb_aligned, adv_ir_shifted)
                    final_pred = unwrap_prediction_tensor(final_raw)

                    shifted_boxes = boxes_xyxy_px + shifts_px.repeat(1, 1, 2)
                    osdm_conf = gather_anchor_conf_for_boxes(
                        final_pred,
                        boxes_xyxy_px,
                        valid_mask,
                        class_ids=class_ids,
                        secondary_boxes_xyxy_px=shifted_boxes,
                        **osdm_options,
                    )
                    osdm_det = _mean_valid(osdm_conf, valid_mask)
                    loss_dis = selected_region_disagreement(
                        final_feats["visible"],
                        final_feats["infrared"],
                        boxes_xyxy_px,
                        valid_mask,
                        object_strides,
                        (img_h, img_w),
                        expected_strides=pyramid_strides,
                    )
                    loss_flat = selected_union_flatten_loss(
                        final_feats["fused"],
                        boxes_xyxy_px,
                        shifted_boxes,
                        valid_mask,
                        object_strides,
                        (img_h, img_w),
                        expected_strides=pyramid_strides,
                    )
                    osdm_attack = (
                        float(loss_cfg["lambda_det"]) * osdm_det
                        + float(loss_cfg["lambda_dis"]) * loss_dis
                        + float(loss_cfg["lambda_flat"]) * loss_flat
                    )
                    osdm_cost = osdm_offset_regularization(
                        shifts_px,
                        object_strides,
                        valid_mask,
                        lambda_reg=float(loss_cfg["lambda_reg"]),
                    )
                    mean_shift_l2 = float(shifts_px.detach().norm(dim=-1)[valid_mask].mean().item())

                host_crops = extract_host_object_crops(
                    imgs_rgb, boxes_xyxy_px, valid_mask, patch_rgb_hat.shape[-2:]
                )
                scm_terms = scm_computer.compute(
                    patch_rgb_hat, host_crops, compute_camouflage=use_camouflage
                )
                if use_camouflage:
                    scm_cost = (
                        float(loss_cfg["lambda_sty"]) * scm_terms["style"]
                        + float(loss_cfg["lambda_cnt"]) * scm_terms["content"]
                        + float(loss_cfg["lambda_col"]) * scm_terms["color"]
                        + float(loss_cfg["lambda_tv"]) * scm_terms["tv"]
                        + float(loss_cfg["lambda_ssim"]) * scm_terms["ssim"]
                        + float(loss_cfg["lambda_lpips"]) * scm_terms["lpips"]
                    )
                else:
                    scm_cost = float(loss_cfg["lambda_tv"]) * scm_terms["tv"]

                total_loss, har_terms = compute_haradv_loss(
                    scm_attack=scm_attack,
                    osdm_attack=osdm_attack,
                    scm_cost=scm_cost,
                    osdm_cost=osdm_cost,
                    loss_cfg=loss_cfg,
                    use_osdm=use_osdm,
                    use_haradv=use_haradv,
                )
                if not torch.isfinite(total_loss):
                    raise RuntimeError(f"Non-finite total loss at epoch {epoch + 1} step {step}")

                total_loss.backward()
                all_params = patch_mgr.trainable_parameters() + (
                    list(generator.parameters()) if use_osdm else []
                )
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        all_params, max_norm=grad_clip, error_if_nonfinite=True
                    ).item()
                )
                optimizer.step()
                patch_mgr.clamp_()
                victim.clear_captured()

                global_step += 1
                epoch_steps += 1

                step_stats = {
                    "total": float(total_loss.item()),
                    "attack": float(har_terms["attack_loss"].item()),
                    "cost": float(har_terms["cost_loss"].item()),
                    "scm_att": float(scm_attack.item()),
                    "scm_cost": float(scm_cost.item()),
                    "osdm_att": float(osdm_attack.item()),
                    "osdm_det": float(osdm_det.item()),
                    "l_dis": float(loss_dis.item()),
                    "l_flat": float(loss_flat.item()),
                    "osdm_cost": float(osdm_cost.item()),
                    "l_sty": float(scm_terms["style"].item()),
                    "l_cnt": float(scm_terms["content"].item()),
                    "l_col": float(scm_terms["color"].item()),
                    "l_tv": float(scm_terms["tv"].item()),
                    "l_ssim": float(scm_terms["ssim"].item()),
                    "l_lpips": float(scm_terms["lpips"].item()),
                    "beta_att": float(har_terms["beta_att"].item()),
                    "beta_cost": float(har_terms["beta_cost"].item()),
                    "shift_l2": mean_shift_l2,
                    "grad_norm": grad_norm,
                }
                for k, v in step_stats.items():
                    epoch_sums[k] = epoch_sums.get(k, 0.0) + v

                if log_interval > 0 and (global_step % log_interval == 0):
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(
                            json.dumps(
                                {
                                    "type": "step",
                                    "epoch": epoch + 1,
                                    "global_step": global_step,
                                    **step_stats,
                                }
                            )
                            + "\n"
                        )

            if not epoch_steps:
                raise RuntimeError(
                    "No valid training targets. Check the split, paired labels and sample limit."
                )
            epoch_means = {k: v / epoch_steps for k, v in epoch_sums.items()}
            elapsed = time.time() - t_epoch
            print(
                f"[Epoch {epoch + 1}/{epochs}] time={elapsed:.1f}s | "
                f"total={epoch_means.get('total', 0):.4f} | "
                f"att={epoch_means.get('attack', 0):.4f} | "
                f"cost={epoch_means.get('cost', 0):.3f} | "
                f"beta_att={epoch_means.get('beta_att', 0):.3f} | "
                f"beta_cost={epoch_means.get('beta_cost', 0):.3f} | "
                f"shift_l2={epoch_means.get('shift_l2', 0):.2f}px"
            )
            if inpaint_cache is not None:
                print(
                    f"  Inpaint cache stats: hits={inpaint_cache.stats['hits']}, "
                    f"misses={inpaint_cache.stats['misses']}"
                )

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "type": "epoch",
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "elapsed_sec": elapsed,
                            **epoch_means,
                        }
                    )
                    + "\n"
                )

            ckpt_payload = {
                "schema": "camoshift_paper_v1",
                "init_weights": str(args.init_weights) if args.init_weights else None,
                "epoch": epoch + 1,
                "global_step": global_step,
                "roi_dim": roi_dim,
                "init_patch": init_patch,
                "config": cfg,
                "ablation": ablation,
                **training_state(patch_mgr, optimizer, generator if use_osdm else None),
                "epoch_metrics": epoch_means,
            }
            checkpoint = ckpt_dir / f"camoshift_epoch_{epoch + 1:03d}.pth"
            torch.save(ckpt_payload, checkpoint)
            torch.save(ckpt_payload, ckpt_dir / "camoshift_latest.pth")
            save_patch_previews(patch_mgr, use_ir_adapter, vis_dir, f"ep{epoch + 1:03d}")

    finally:
        victim.close()
    return checkpoint, epoch_means


if __name__ == "__main__":
    main()
