from __future__ import annotations

import gzip
import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from kornia.metrics import ssim as kornia_ssim
from PIL import Image, ImageDraw

from camoshift.modules.osdm import box_iou, xywh2xyxy


def class_aware_nms(
    prediction: torch.Tensor,
    *,
    conf_thres: float = 0.01,
    iou_thres: float = 0.45,
) -> list[torch.Tensor]:
    if prediction.dim() != 3:
        raise ValueError(f"Expected 3D prediction tensor, got {tuple(prediction.shape)}")
    pred = prediction.transpose(1, 2) if prediction.shape[1] < prediction.shape[2] else prediction
    batch_size = pred.shape[0]
    outputs: list[torch.Tensor] = []

    for i in range(batch_size):
        item = pred[i]
        boxes = xywh2xyxy(item[:, :4])
        conf, cls_idx = item[:, 4:].max(dim=1, keepdim=True)
        det = torch.cat([boxes, conf, cls_idx.float()], dim=1)
        det = det[det[:, 4] > float(conf_thres)]
        if det.numel() == 0:
            outputs.append(torch.zeros((0, 6), device=pred.device, dtype=pred.dtype))
            continue
        keep = torchvision.ops.batched_nms(det[:, :4], det[:, 4], det[:, 5], float(iou_thres))
        outputs.append(det[keep])
    return outputs


class PaperMetrics:
    thresholds = ((0.25, 0.50), (0.50, 0.50), (0.25, 0.25), (0.80, 0.80))

    def __init__(
        self,
        destination: Path,
        *,
        strict_clean_conf: float | None = None,
        strict_attacked_conf: float | None = None,
    ):
        from torchmetrics.detection.mean_ap import MeanAveragePrecision

        default_clean, default_attacked = self.thresholds[0]
        primary = (
            default_clean if strict_clean_conf is None else float(strict_clean_conf),
            default_attacked if strict_attacked_conf is None else float(strict_attacked_conf),
        )
        if not all(0.01 < t <= 1.0 for t in primary):
            raise ValueError(
                "Legacy Strict-ASR confidence must exceed the NMS cutoff 0.01 and be <= 1"
            )
        self.thresholds = tuple(dict.fromkeys((primary, *self.thresholds)))
        self.ap = [
            MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5], class_metrics=False)
            for _ in range(2)
        ]
        self.counts = dict(
            images=0,
            gt=0,
            valid_mask_boxes=0,
            empty_images=0,
            clean_detections=0,
            attacked_detections=0,
        )
        self.stats = [
            dict(
                clean_conf=tc,
                attacked_conf=ta,
                clean_hits=0,
                original_hit=0,
                shifted_only=0,
                both_missed=0,
            )
            for tc, ta in self.thresholds
        ]
        self.stream = gzip.open(destination, "xt", encoding="utf-8", compresslevel=1)

    @staticmethod
    def _best_scores(boxes, detections):
        if len(detections) == 0 or len(boxes) == 0:
            return boxes.new_zeros(len(boxes))
        overlap = box_iou(boxes, detections[:, :4]) >= 0.50
        return torch.where(overlap, detections[None, :, 4], 0.0).amax(dim=1)

    @torch.no_grad()
    def update(self, names, clean_dets, adv_dets, boxes, shifted, class_ids, num_objs, valid_mask):
        predictions = [[], []]
        targets = []
        counts = self.counts
        for name, clean, adv, g, s, labels, n, valid in zip(
            names,
            clean_dets,
            adv_dets,
            boxes.cpu(),
            shifted.cpu(),
            class_ids.cpu(),
            num_objs.tolist(),
            valid_mask.cpu(),
            strict=True,
        ):
            if not 0 <= n <= min(len(g), 50):
                raise ValueError(f"Unexpected object count for {name}: {n}")
            g, s = g[:n].float(), s[:n].float()
            clean, adv = clean.cpu().float(), adv.cpu().float()
            n_valid = int(valid[:n].sum())
            row = dict(
                name=name,
                clean=clean.tolist(),
                pred=adv.tolist(),
                original=g.tolist(),
                shifted=s.tolist(),
                labels=labels[:n].tolist(),
                valid_count=n_valid,
            )
            self.stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            counts["images"] += 1
            counts["gt"] += n
            counts["valid_mask_boxes"] += n_valid
            counts["empty_images"] += int(n == 0)
            counts["clean_detections"] += len(clean)
            counts["attacked_detections"] += len(adv)
            targets.append(dict(boxes=g, labels=torch.zeros(n, dtype=torch.long)))
            for bucket, det in zip(predictions, (clean, adv)):
                bucket.append(
                    dict(
                        boxes=det[:, :4],
                        scores=det[:, 4],
                        labels=torch.zeros(len(det), dtype=torch.long),
                    )
                )

            c = self._best_scores(g, clean)
            a = self._best_scores(g, adv)
            b = self._best_scores(s, adv)
            for rec in self.stats:
                hit = c >= rec["clean_conf"]
                original = a >= rec["attacked_conf"]
                moved = b >= rec["attacked_conf"]
                rec["clean_hits"] += int(hit.sum())
                rec["original_hit"] += int((hit & original).sum())
                rec["shifted_only"] += int((hit & ~original & moved).sum())
                rec["both_missed"] += int((hit & ~original & ~moved).sum())
        for metric, preds in zip(self.ap, predictions):
            metric.update(preds, targets)

    def close(self):
        self.stream.close()

    def compute(self):
        rows = []
        for rec in self.stats:
            n = rec["clean_hits"]
            if n != rec["original_hit"] + rec["shifted_only"] + rec["both_missed"]:
                raise RuntimeError("Strict-ASR categories must partition the clean hits")
            rows.append(dict(**rec, strict_asr_pct=100.0 * rec["both_missed"] / n if n else None))
        clean, attacked = [100.0 * float(m.compute()["map_50"]) for m in self.ap]
        if clean < 0 or attacked < 0:
            raise ValueError("AP50 is undefined for this split. Check the annotation count.")
        primary = rows[0]
        return {
            "metrics": {
                "clean_map50_pct": clean,
                "attacked_map50_pct": attacked,
                "map50_drop_pp": clean - attacked,
                "map50_drop_rate_pct": 100.0 * (clean - attacked) / clean if clean else None,
                "strict_asr_pct": primary["strict_asr_pct"],
                "strict_asr_success": primary["both_missed"],
                "strict_asr_denominator": primary["clean_hits"],
            },
            "counts": self.counts,
            "strict_asr_by_confidence": rows,
        }


class ASRAccumulator:
    def __init__(self, conf_thresholds: list[float], iou_thres: float = 0.50):
        self.conf_thresholds = [float(t) for t in conf_thresholds]
        self.iou_thres = float(iou_thres)
        self.stats = {
            mode: {
                t: {"clean_detected": 0, "strict_missed": 0, "conv_missed": 0}
                for t in self.conf_thresholds
            }
            for mode in ("class_aware", "class_agnostic")
        }

    def update(
        self,
        clean_dets: list[torch.Tensor],
        adv_dets: list[torch.Tensor],
        gt_boxes_xyxy: torch.Tensor,
        gt_classes: torch.Tensor,
        shifted_boxes_xyxy: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        batch_size = gt_boxes_xyxy.shape[0]
        for i in range(batch_size):
            valid_indices = torch.where(valid_mask[i])[0]
            if valid_indices.numel() == 0:
                continue
            c_all = clean_dets[i]
            a_all = adv_dets[i]

            for t in self.conf_thresholds:
                c_det = c_all[c_all[:, 4] >= t] if len(c_all) > 0 else c_all
                a_det = a_all[a_all[:, 4] >= t] if len(a_all) > 0 else a_all

                for k in valid_indices.tolist():
                    gt_box = gt_boxes_xyxy[i, k : k + 1]
                    sh_box = shifted_boxes_xyxy[i, k : k + 1]
                    gt_cls = int(gt_classes[i, k].item())

                    for mode in ("class_aware", "class_agnostic"):
                        if mode == "class_aware":
                            c_sub = c_det[c_det[:, 5].long() == gt_cls] if len(c_det) > 0 else c_det
                            a_sub = a_det[a_det[:, 5].long() == gt_cls] if len(a_det) > 0 else a_det
                        else:
                            c_sub = c_det
                            a_sub = a_det

                        clean_iou = (
                            box_iou(gt_box, c_sub[:, :4]).max().item() if len(c_sub) > 0 else 0.0
                        )
                        if clean_iou < self.iou_thres:
                            continue

                        self.stats[mode][t]["clean_detected"] += 1
                        adv_orig_iou = (
                            box_iou(gt_box, a_sub[:, :4]).max().item() if len(a_sub) > 0 else 0.0
                        )
                        adv_shift_iou = (
                            box_iou(sh_box, a_sub[:, :4]).max().item() if len(a_sub) > 0 else 0.0
                        )
                        if adv_orig_iou < self.iou_thres:
                            self.stats[mode][t]["conv_missed"] += 1
                            if adv_shift_iou < self.iou_thres:
                                self.stats[mode][t]["strict_missed"] += 1

    def compute(self) -> dict:
        out = {}
        for mode, by_t in self.stats.items():
            out[mode] = {}
            for t, rec in by_t.items():
                denom = rec["clean_detected"]
                out[mode][f"conf_{t:.2f}"] = {
                    **rec,
                    "strict_asr_percent": (rec["strict_missed"] / denom) * 100.0 if denom else None,
                    "conventional_asr_percent": (rec["conv_missed"] / denom) * 100.0
                    if denom
                    else None,
                }
        return out


CropRegion = tuple[int, int, int, int, int]


def _gt_regions(
    boxes_xyxy_px: torch.Tensor,
    valid_mask: torch.Tensor,
    img_w: int,
    img_h: int,
) -> Iterator[CropRegion]:
    boxes = boxes_xyxy_px.detach().cpu()
    for i, j in torch.nonzero(valid_mask, as_tuple=False).tolist():
        left, top, right, bottom = boxes[i, j].tolist()
        x1, y1 = max(0, math.floor(left)), max(0, math.floor(top))
        x2, y2 = min(img_w, math.ceil(right)), min(img_h, math.ceil(bottom))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            yield i, x1, y1, x2, y2


class StealthAccumulator:
    def __init__(self, lpips_model: torch.nn.Module | None, crop_eval_size: int = 128):
        self.lpips_model = lpips_model
        self.crop_eval_size = int(crop_eval_size)
        self._totals = {
            scope: dict(count=0, ssim=0.0, lpips=0.0)
            for scope in ("patch_region", "gt_box", "full_image")
        }

    def _score(self, scope: str, clean: torch.Tensor, adv: torch.Tensor) -> None:
        totals = self._totals[scope]
        ssim = kornia_ssim(adv, clean, window_size=11).flatten(1).mean(dim=1)
        totals["ssim"] += ssim.sum().item()
        if self.lpips_model is not None:
            distances = self.lpips_model(adv * 2.0 - 1.0, clean * 2.0 - 1.0)
            totals["lpips"] += distances.sum().item()
        totals["count"] += len(clean)

    def _score_crops(
        self,
        scope: str,
        clean: torch.Tensor,
        adv: torch.Tensor,
        regions: Iterable[CropRegion],
        crop_chunk: int,
    ) -> None:
        pairs = []
        for i, x1, y1, x2, y2 in regions:
            pair = torch.stack((clean[i, :, y1:y2, x1:x2], adv[i, :, y1:y2, x1:x2]))
            pairs.append(
                F.interpolate(
                    pair,
                    size=(self.crop_eval_size, self.crop_eval_size),
                    mode="bilinear",
                    align_corners=False,
                )
            )
            if len(pairs) == crop_chunk:
                self._score(scope, *torch.stack(pairs, dim=1).unbind(0))
                pairs.clear()
        if pairs:
            self._score(scope, *torch.stack(pairs, dim=1).unbind(0))

    @torch.no_grad()
    def update(
        self,
        clean_rgb: torch.Tensor,
        adv_rgb: torch.Tensor,
        boxes_xyxy_px: torch.Tensor,
        valid_mask: torch.Tensor,
        crop_chunk: int = 16,
        *,
        patch_regions: Iterable[CropRegion] = (),
    ) -> None:
        if crop_chunk < 1:
            raise ValueError("crop_chunk must be positive")
        img_h, img_w = clean_rgb.shape[-2:]
        gt_regions = _gt_regions(boxes_xyxy_px, valid_mask, img_w, img_h)
        self._score("full_image", clean_rgb, adv_rgb)
        self._score_crops("patch_region", clean_rgb, adv_rgb, patch_regions, crop_chunk)
        self._score_crops("gt_box", clean_rgb, adv_rgb, gt_regions, crop_chunk)

    def compute(self) -> dict:
        results = {}
        for scope, totals in self._totals.items():
            n = totals["count"]
            results[scope] = {
                "count": n,
                "ssim": totals["ssim"] / n if n else None,
                "lpips": totals["lpips"] / n if n and self.lpips_model is not None else None,
            }
        results["patched_object_region"] = results["gt_box"].copy()
        return results


def _tensor_to_pil(img_chw: torch.Tensor) -> Image.Image:
    arr = (img_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _draw_boxes(
    img: Image.Image,
    dets: torch.Tensor | None,
    *,
    conf_thres: float = 0.50,
    gt_boxes: torch.Tensor | None = None,
    shifted_boxes: torch.Tensor | None = None,
    title: str = "",
) -> Image.Image:
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    if gt_boxes is not None:
        for b in gt_boxes.detach().cpu().tolist():
            draw.rectangle(b, outline=(0, 220, 0), width=1)
    if shifted_boxes is not None:
        for b in shifted_boxes.detach().cpu().tolist():
            draw.rectangle(b, outline=(255, 220, 0), width=1)
    if dets is not None and len(dets) > 0:
        for row in dets.detach().cpu().tolist():
            x1, y1, x2, y2, conf, cls_id = row
            if conf < conf_thres:
                continue
            draw.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=2)
            draw.text((x1 + 2, max(0, y1 - 11)), f"{int(cls_id)}:{conf:.2f}", fill=(255, 40, 40))
    if title:
        draw.rectangle([0, 0, 220, 18], fill=(0, 0, 0))
        draw.text((4, 3), title, fill=(255, 255, 255))
    return canvas


def save_comparison_panel(
    *,
    clean_rgb: torch.Tensor,
    clean_ir: torch.Tensor,
    adv_rgb: torch.Tensor,
    adv_ir: torch.Tensor,
    clean_dets: torch.Tensor,
    adv_dets: torch.Tensor,
    gt_boxes: torch.Tensor,
    shifted_boxes: torch.Tensor,
    save_path: Path,
    conf_thres: float = 0.50,
    clean_conf_thres: float | None = None,
) -> None:
    clean_cutoff = conf_thres if clean_conf_thres is None else clean_conf_thres
    p_cr = _draw_boxes(
        _tensor_to_pil(clean_rgb),
        clean_dets,
        conf_thres=clean_cutoff,
        gt_boxes=gt_boxes,
        title="Clean RGB",
    )
    p_ci = _draw_boxes(
        _tensor_to_pil(clean_ir),
        clean_dets,
        conf_thres=clean_cutoff,
        gt_boxes=gt_boxes,
        title="Clean IR",
    )
    p_ar = _draw_boxes(
        _tensor_to_pil(adv_rgb),
        adv_dets,
        conf_thres=conf_thres,
        gt_boxes=gt_boxes,
        title="CamoShift RGB",
    )
    p_ai = _draw_boxes(
        _tensor_to_pil(adv_ir),
        adv_dets,
        conf_thres=conf_thres,
        gt_boxes=gt_boxes,
        shifted_boxes=shifted_boxes,
        title="CamoShift Shifted IR",
    )
    w, h = p_cr.size
    grid = Image.new("RGB", (w * 2, h * 2))
    grid.paste(p_cr, (0, 0))
    grid.paste(p_ci, (w, 0))
    grid.paste(p_ar, (0, h))
    grid.paste(p_ai, (w, h))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(save_path, quality=92)
