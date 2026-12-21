from __future__ import annotations

import kornia.filters as KF
import kornia.geometry.transform as K
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.ops import roi_align


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2.0
    y[..., 1] = x[..., 1] - x[..., 3] / 2.0
    y[..., 2] = x[..., 0] + x[..., 2] / 2.0
    y[..., 3] = x[..., 1] + x[..., 3] / 2.0
    return y


def bboxes_norm_to_xyxy_px(bboxes_norm: torch.Tensor, img_w: int, img_h: int) -> torch.Tensor:
    cx, cy, w, h = (
        bboxes_norm[..., 0],
        bboxes_norm[..., 1],
        bboxes_norm[..., 2],
        bboxes_norm[..., 3],
    )
    x1 = (cx - w / 2.0) * float(img_w)
    y1 = (cy - h / 2.0) * float(img_h)
    x2 = (cx + w / 2.0) * float(img_w)
    y2 = (cy + h / 2.0) * float(img_h)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    if box1.numel() == 0 or box2.numel() == 0:
        return torch.zeros((box1.shape[0], box2.shape[0]), device=box1.device, dtype=box1.dtype)
    area1 = (box1[:, 2] - box1[:, 0]).clamp(min=0.0) * (box1[:, 3] - box1[:, 1]).clamp(min=0.0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(min=0.0) * (box2[:, 3] - box2[:, 1]).clamp(min=0.0)
    lt = torch.max(box1[:, None, :2], box2[:, :2])
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2 - inter + 1e-9
    return inter / union


def assign_stride_to_bbox(
    bboxes_norm: torch.Tensor,
    img_w: int,
    img_h: int,
    *,
    kappa: float = 2.5,
    pyramid_strides: tuple[float, ...] = (8.0, 16.0, 32.0),
) -> torch.Tensor:
    w_px = (bboxes_norm[..., 2] * float(img_w)).clamp_min(1e-6)
    h_px = (bboxes_norm[..., 3] * float(img_h)).clamp_min(1e-6)
    obj_scale = torch.sqrt(w_px * h_px)

    strides = obj_scale.new_tensor(tuple(float(s) for s in pyramid_strides))
    cost = (torch.log2(obj_scale.unsqueeze(-1) / strides) - float(kappa)).abs()
    min_cost = cost.min(dim=-1, keepdim=True).values
    tied = torch.isclose(cost, min_cost, rtol=0.0, atol=1e-7)
    level_ids = torch.arange(strides.numel(), device=obj_scale.device)
    selected = torch.where(tied, level_ids, level_ids.new_full((), -1)).max(dim=-1).values
    return strides[selected]


def _infer_level_strides(
    fpn_features: tuple[torch.Tensor, ...],
    image_hw: tuple[int, int],
    expected_strides: tuple[float, ...] = (8.0, 16.0, 32.0),
) -> list[float]:
    img_h, img_w = image_hw
    strides = []
    for feat in fpn_features:
        fh, fw = feat.shape[-2:]
        sh = img_h / float(fh)
        sw = img_w / float(fw)
        if abs(sh - sw) > 1e-4:
            raise ValueError(f"Non-uniform feature stride: ({sh}, {sw})")
        strides.append(0.5 * (sh + sw))
    if len(strides) != len(expected_strides) or any(
        abs(a - b) > 1e-4 for a, b in zip(strides, expected_strides)
    ):
        raise ValueError(f"Expected FPN strides {expected_strides}, got {tuple(strides)}")
    return strides


def _selected_level_indices(
    fpn_features: tuple[torch.Tensor, ...],
    object_strides: torch.Tensor,
    image_hw: tuple[int, int],
    expected_strides: tuple[float, ...] = (8.0, 16.0, 32.0),
) -> torch.Tensor:
    level_strides = object_strides.new_tensor(
        _infer_level_strides(fpn_features, image_hw, expected_strides)
    )
    return (
        (
            torch.log2(object_strides.clamp_min(1.0)).unsqueeze(-1)
            - torch.log2(level_strides.clamp_min(1.0))
        )
        .abs()
        .argmin(dim=-1)
    )


def extract_scale_aware_roi_features(
    fpn_features: tuple[torch.Tensor, ...],
    boxes_xyxy_px: torch.Tensor,
    valid_mask: torch.Tensor,
    object_strides: torch.Tensor,
    image_hw: tuple[int, int],
    *,
    output_size: int = 3,
    expected_strides: tuple[float, ...] = (8.0, 16.0, 32.0),
) -> torch.Tensor:
    batch, max_objs, _ = boxes_xyxy_px.shape
    img_h, img_w = image_hw
    levels = _selected_level_indices(fpn_features, object_strides, image_hw, expected_strides)
    max_channels = max(int(f.shape[1]) for f in fpn_features)
    output = boxes_xyxy_px.new_zeros((batch, max_objs, max_channels, output_size, output_size))

    for level_idx, feat in enumerate(fpn_features):
        positions = torch.nonzero(valid_mask & (levels == level_idx), as_tuple=False)
        if positions.numel() == 0:
            continue
        fh, fw = feat.shape[-2:]
        rois = []
        for img_idx, obj_idx in positions.tolist():
            x1, y1, x2, y2 = boxes_xyxy_px[img_idx, obj_idx]
            rois.append(
                torch.stack(
                    [
                        x1.new_tensor(float(img_idx)),
                        x1 * (fw / float(img_w)),
                        y1 * (fh / float(img_h)),
                        x2 * (fw / float(img_w)),
                        y2 * (fh / float(img_h)),
                    ]
                )
            )
        pooled = roi_align(
            feat,
            torch.stack(rois),
            output_size=(output_size, output_size),
            spatial_scale=1.0,
            aligned=True,
        )
        if pooled.shape[1] < max_channels:
            pooled = F.pad(pooled, (0, 0, 0, 0, 0, max_channels - pooled.shape[1]))
        for row, (img_idx, obj_idx) in enumerate(positions.tolist()):
            output[img_idx, obj_idx] = pooled[row]

    return output


class OffsetGeneratorPerObject(nn.Module):
    def __init__(self, roi_dim: int, hidden_dim: int = 128, use_input_norm: bool = False):
        super().__init__()
        self.roi_dim = int(roi_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_input_norm = bool(use_input_norm)
        if self.use_input_norm:
            self.input_norm = nn.LayerNorm(self.roi_dim)
        else:
            self.input_norm = None
        self.mlp = nn.Sequential(
            nn.Linear(self.roi_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 2),
        )
        if self.use_input_norm:
            nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.mlp[-1].bias)

    def _run_mlp(self, flat: torch.Tensor) -> torch.Tensor:
        if self.input_norm is not None:
            flat = self.input_norm(flat)
        return self.mlp(flat)

    def forward(self, roi_feats: torch.Tensor) -> torch.Tensor:
        if roi_feats.dim() == 2:
            return self._run_mlp(roi_feats)
        if roi_feats.dim() < 3:
            raise ValueError(f"Expected batched RoI features, got {tuple(roi_feats.shape)}")
        b, m = roi_feats.shape[:2]
        return self._run_mlp(roi_feats.reshape(b * m, -1)).reshape(b, m, 2)


def compute_bounded_shifts(
    raw_logits: torch.Tensor,
    obj_strides: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    alpha: float = 1.5,
) -> torch.Tensor:
    shifts = float(alpha) * obj_strides.unsqueeze(-1) * torch.tanh(raw_logits)
    return shifts * valid_mask.unsqueeze(-1).to(shifts.dtype)


def compute_valid_mask(
    all_bboxes_norm: torch.Tensor,
    num_objs: torch.Tensor,
    img_w: int,
    img_h: int,
) -> torch.Tensor:
    b, m, _ = all_bboxes_norm.shape
    valid = torch.zeros((b, m), dtype=torch.bool, device=all_bboxes_norm.device)
    boxes_cpu = all_bboxes_norm.detach().cpu()
    counts_cpu = num_objs.detach().cpu().tolist()
    for i in range(b):
        for k in range(int(counts_cpu[i])):
            cx, cy, w, h = boxes_cpu[i, k].tolist()
            x1 = int(max(0, (cx - w / 2.0) * img_w))
            x2 = int(min(img_w, (cx + w / 2.0) * img_w))
            y1 = int(max(0, (cy - h / 2.0) * img_h))
            y2 = int(min(img_h, (cy + h / 2.0) * img_h))
            if x2 > x1 and y2 > y1:
                valid[i, k] = True
    return valid


class MultiObjectSynthesis(nn.Module):
    def __init__(
        self,
        img_size: tuple[int, int] = (640, 640),
        blur_kernel: int = 15,
        blur_sigma: float = 5.0,
        translate_chunk: int = 8,
    ):
        super().__init__()
        self.img_h, self.img_w = int(img_size[0]), int(img_size[1])
        self.blur_kernel = int(blur_kernel)
        self.blur_sigma = float(blur_sigma)
        self.translate_chunk = max(1, int(translate_chunk))
        if self.blur_kernel % 2 == 0:
            raise ValueError("Gaussian blur_kernel must be odd.")

    def create_union_mask(
        self, all_bboxes_norm: torch.Tensor, num_objs: torch.Tensor
    ) -> torch.Tensor:
        b = all_bboxes_norm.shape[0]
        masks = torch.zeros((b, 1, self.img_h, self.img_w), device=all_bboxes_norm.device)
        boxes_cpu = all_bboxes_norm.detach().cpu()
        counts_cpu = num_objs.detach().cpu().tolist()
        for i in range(b):
            for k in range(int(counts_cpu[i])):
                cx, cy, w, h = boxes_cpu[i, k].tolist()
                x1 = int(max(0, (cx - w / 2.0) * self.img_w))
                x2 = int(min(self.img_w, (cx + w / 2.0) * self.img_w))
                y1 = int(max(0, (cy - h / 2.0) * self.img_h))
                y2 = int(min(self.img_h, (cy + h / 2.0) * self.img_h))
                if x2 > x1 and y2 > y1:
                    masks[i, :, y1:y2, x1:x2] = 1.0
        return masks

    def create_obj_masks(
        self, all_bboxes_norm: torch.Tensor, num_objs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, m, _ = all_bboxes_norm.shape
        obj_masks = torch.zeros((b, m, 1, self.img_h, self.img_w), device=all_bboxes_norm.device)
        valid = torch.zeros((b, m), dtype=torch.bool, device=all_bboxes_norm.device)
        boxes_cpu = all_bboxes_norm.detach().cpu()
        counts_cpu = num_objs.detach().cpu().tolist()

        for i in range(b):
            count = int(counts_cpu[i])
            for k in range(count):
                cx, cy, w, h = boxes_cpu[i, k].tolist()
                x1 = int(max(0, (cx - w / 2.0) * self.img_w))
                x2 = int(min(self.img_w, (cx + w / 2.0) * self.img_w))
                y1 = int(max(0, (cy - h / 2.0) * self.img_h))
                y2 = int(min(self.img_h, (cy + h / 2.0) * self.img_h))
                if x2 <= x1 or y2 <= y1:
                    continue
                valid[i, k] = True
                obj_masks[i, k, :, y1:y2, x1:x2] = 1.0

            if count > 0:
                soft_chunks = []
                for start in range(0, count, self.translate_chunk):
                    sub = KF.gaussian_blur2d(
                        obj_masks[i, start : min(count, start + self.translate_chunk)],
                        (self.blur_kernel, self.blur_kernel),
                        (self.blur_sigma, self.blur_sigma),
                    )
                    soft_chunks.append(sub)
                obj_masks[i, :count] = torch.cat(soft_chunks, dim=0)

        return obj_masks, valid

    def _create_single_image_soft_masks(
        self, boxes_norm_i: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = boxes_norm_i.device
        boxes_cpu = boxes_norm_i[:count].detach().cpu()
        valid_indices: list[int] = []
        rects: list[tuple[int, int, int, int]] = []
        for k in range(count):
            cx, cy, w, h = boxes_cpu[k].tolist()
            x1 = int(max(0, (cx - w / 2.0) * self.img_w))
            x2 = int(min(self.img_w, (cx + w / 2.0) * self.img_w))
            y1 = int(max(0, (cy - h / 2.0) * self.img_h))
            y2 = int(min(self.img_h, (cy + h / 2.0) * self.img_h))
            if x2 > x1 and y2 > y1:
                valid_indices.append(k)
                rects.append((x1, y1, x2, y2))

        n_valid = len(valid_indices)
        if n_valid == 0:
            return (
                torch.zeros((0, 1, self.img_h, self.img_w), device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
            )

        masks = torch.zeros((n_valid, 1, self.img_h, self.img_w), device=device)
        for row, (x1, y1, x2, y2) in enumerate(rects):
            masks[row, :, y1:y2, x1:x2] = 1.0

        soft_chunks = []
        for start in range(0, n_valid, self.translate_chunk):
            sub = KF.gaussian_blur2d(
                masks[start : min(n_valid, start + self.translate_chunk)],
                (self.blur_kernel, self.blur_kernel),
                (self.blur_sigma, self.blur_sigma),
            )
            soft_chunks.append(sub)

        return (
            torch.cat(soft_chunks, dim=0),
            torch.tensor(valid_indices, dtype=torch.long, device=device),
        )

    def forward(
        self,
        imgs_ir: torch.Tensor,
        inpainted_bg_ir: torch.Tensor,
        all_bboxes_norm: torch.Tensor,
        num_objs: torch.Tensor,
        shifts_px: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, m, _ = all_bboxes_norm.shape
        valid = torch.zeros((b, m), dtype=torch.bool, device=all_bboxes_norm.device)
        boxes_xyxy = bboxes_norm_to_xyxy_px(all_bboxes_norm, self.img_w, self.img_h)
        lower_edges = boxes_xyxy[..., 3]
        counts_cpu = num_objs.detach().cpu().tolist()

        outputs: list[torch.Tensor] = []
        shifted_unions: list[torch.Tensor] = []
        c_ir = imgs_ir.shape[1]
        use_ckpt = torch.is_grad_enabled() and (imgs_ir.requires_grad or shifts_px.requires_grad)

        def _apply_chunk(cur_out, cur_union, img_i_t, masks_c_t, shifts_c_t):
            layers_c = img_i_t * masks_c_t
            stacked = torch.cat([layers_c, masks_c_t], dim=1)
            translated = K.translate(stacked, shifts_c_t)
            sh_layers = translated[:, :c_ir]
            sh_masks = translated[:, c_ir:]
            for j in range(sh_masks.shape[0]):
                m_j = sh_masks[j : j + 1]
                cur_out = cur_out * (1.0 - m_j) + sh_layers[j : j + 1]
                cur_union = torch.maximum(cur_union, m_j)
            return cur_out, cur_union

        for i in range(b):
            out = inpainted_bg_ir[i : i + 1]
            shifted_union = torch.zeros_like(out[:, :1])
            count = int(counts_cpu[i])
            if count > 0:
                img_masks, orig_idxs = self._create_single_image_soft_masks(
                    all_bboxes_norm[i], count
                )
                if orig_idxs.numel() > 0:
                    valid[i, orig_idxs] = True
                    order = torch.argsort(lower_edges[i, orig_idxs])
                    img_masks = img_masks[order]
                    orig_idxs = orig_idxs[order]
                    img_i = imgs_ir[i : i + 1]
                    for start in range(0, int(orig_idxs.numel()), self.translate_chunk):
                        end = start + self.translate_chunk
                        masks_c = img_masks[start:end]
                        shifts_c = shifts_px[i, orig_idxs[start:end]]
                        if use_ckpt:
                            out, shifted_union = checkpoint(
                                _apply_chunk,
                                out,
                                shifted_union,
                                img_i,
                                masks_c,
                                shifts_c,
                                use_reentrant=False,
                            )
                        else:
                            out, shifted_union = _apply_chunk(
                                out, shifted_union, img_i, masks_c, shifts_c
                            )

            outputs.append(out)
            shifted_unions.append(shifted_union)

        return torch.cat(outputs, dim=0), valid, torch.cat(shifted_unions, dim=0)


def _box_to_feature_slice(
    box_xyxy_px: torch.Tensor, feature_hw: tuple[int, int], image_hw: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    fh, fw = feature_hw
    ih, iw = image_hw
    x1, y1, x2, y2 = box_xyxy_px
    ix1 = max(0, min(fw, int(torch.floor(x1 * fw / float(iw)).item())))
    iy1 = max(0, min(fh, int(torch.floor(y1 * fh / float(ih)).item())))
    ix2 = max(0, min(fw, int(torch.ceil(x2 * fw / float(iw)).item())))
    iy2 = max(0, min(fh, int(torch.ceil(y2 * fh / float(ih)).item())))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return iy1, iy2, ix1, ix2


def selected_region_disagreement(
    visible_features: tuple[torch.Tensor, ...],
    infrared_features: tuple[torch.Tensor, ...],
    boxes_xyxy_px: torch.Tensor,
    valid_mask: torch.Tensor,
    object_strides: torch.Tensor,
    image_hw: tuple[int, int],
    *,
    expected_strides: tuple[float, ...] = (8.0, 16.0, 32.0),
    eps: float = 1e-6,
) -> torch.Tensor:
    levels = _selected_level_indices(visible_features, object_strides, image_hw, expected_strides)
    losses: list[torch.Tensor] = []
    for img_idx, obj_idx in torch.nonzero(valid_mask, as_tuple=False).tolist():
        lvl = int(levels[img_idx, obj_idx].item())
        vis = visible_features[lvl]
        ir = infrared_features[lvl]
        region = _box_to_feature_slice(boxes_xyxy_px[img_idx, obj_idx], vis.shape[-2:], image_hw)
        if region is None:
            continue
        y1, y2, x1, x2 = region
        v_vec = vis[img_idx, :, y1:y2, x1:x2].flatten(1).transpose(0, 1)
        i_vec = ir[img_idx, :, y1:y2, x1:x2].flatten(1).transpose(0, 1)
        dot = (v_vec * i_vec).sum(dim=1)
        norm_product = v_vec.norm(dim=1) * i_vec.norm(dim=1)
        losses.append((dot / (norm_product + eps)).mean())
    if not losses:
        return boxes_xyxy_px.new_zeros(())
    return torch.stack(losses).mean()


def selected_union_flatten_loss(
    fused_features: tuple[torch.Tensor, ...],
    original_boxes_xyxy_px: torch.Tensor,
    shifted_boxes_xyxy_px: torch.Tensor,
    valid_mask: torch.Tensor,
    object_strides: torch.Tensor,
    image_hw: tuple[int, int],
    *,
    expected_strides: tuple[float, ...] = (8.0, 16.0, 32.0),
    eps: float = 0.0,
) -> torch.Tensor:
    levels = _selected_level_indices(fused_features, object_strides, image_hw, expected_strides)
    losses: list[torch.Tensor] = []
    for img_idx, obj_idx in torch.nonzero(valid_mask, as_tuple=False).tolist():
        lvl = int(levels[img_idx, obj_idx].item())
        feat = fused_features[lvl]
        mask = torch.zeros(feat.shape[-2:], dtype=torch.bool, device=feat.device)
        for boxes in (original_boxes_xyxy_px, shifted_boxes_xyxy_px):
            region = _box_to_feature_slice(boxes[img_idx, obj_idx], feat.shape[-2:], image_hw)
            if region is None:
                continue
            y1, y2, x1, x2 = region
            mask[y1:y2, x1:x2] = True
        if not mask.any():
            continue
        vals = feat[img_idx, :, mask].reshape(-1)
        if eps == 0:
            losses.append(vals.std(unbiased=False))
        else:
            losses.append(torch.sqrt(vals.var(unbiased=False) + eps))
    if not losses:
        return original_boxes_xyxy_px.new_zeros(())
    return torch.stack(losses).mean()


def osdm_offset_regularization(
    shifts_px: torch.Tensor,
    object_strides: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    lambda_reg: float = 0.05,
) -> torch.Tensor:
    if not valid_mask.any():
        return shifts_px.new_zeros(())
    shift_l1 = shifts_px.abs().sum(dim=-1)
    normalized = shift_l1 / object_strides.clamp_min(1e-6)
    return float(lambda_reg) * normalized[valid_mask].mean()


def gather_anchor_conf_for_boxes(
    pred_tensor: torch.Tensor,
    target_boxes_xyxy_px: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    class_ids: torch.Tensor | None = None,
    secondary_boxes_xyxy_px: torch.Tensor | None = None,
    target_class_mode: str = "gt",
    iou_thres: float = 0.0,
    topk: int = 0,
    reduce: str = "mean",
) -> torch.Tensor:
    if pred_tensor.dim() != 3:
        raise ValueError(f"Expected 3D prediction tensor, got {tuple(pred_tensor.shape)}")
    if target_class_mode not in {"gt", "max"} or reduce not in {"mean", "max"}:
        raise ValueError("Expected class mode gt/max and reduction mean/max")
    if not 0 <= iou_thres <= 1 or topk < 0:
        raise ValueError("Expected IoU threshold in [0, 1] and nonnegative topk")
    if target_class_mode == "gt" and class_ids is None:
        raise ValueError("Target-class loss requires class_ids")
    pred = (
        pred_tensor.transpose(1, 2)
        if pred_tensor.shape[2] < 5 or 5 <= pred_tensor.shape[1] < pred_tensor.shape[2]
        else pred_tensor
    )
    if pred.shape[-1] < 5:
        raise ValueError(f"Prediction tensor has too few channels: {tuple(pred.shape)}")

    boxes_xyxy = xywh2xyxy(pred[..., :4].detach())
    cls_scores = pred[..., 4:]
    output = pred.new_zeros((pred.shape[0], target_boxes_xyxy_px.shape[1]))
    for img_idx in range(pred.shape[0]):
        valid_indices = torch.where(valid_mask[img_idx])[0]
        if valid_indices.numel() == 0:
            continue
        targets_img = target_boxes_xyxy_px[img_idx, valid_indices].detach()
        ious_mat = box_iou(targets_img, boxes_xyxy[img_idx])
        if secondary_boxes_xyxy_px is not None:
            sec_img = secondary_boxes_xyxy_px[img_idx, valid_indices].detach()
            ious_mat = torch.maximum(ious_mat, box_iou(sec_img, boxes_xyxy[img_idx]))

        cls_img = cls_scores[img_idx]
        if target_class_mode == "gt":
            ids = class_ids[img_idx, valid_indices].long()
            if ((ids < 0) | (ids >= cls_img.shape[-1])).any():
                raise ValueError("Ground-truth class outside the detector's class range")
            scores = cls_img.index_select(1, ids).transpose(0, 1)
        else:
            scores = cls_img.max(dim=-1).values.expand_as(ious_mat)

        if 0 < topk < ious_mat.shape[1]:
            ious_mat, idx = ious_mat.topk(topk, dim=1)
            scores = scores.gather(1, idx)
        candidates = ious_mat > 0 if iou_thres == 0 else ious_mat >= iou_thres
        matched = scores.masked_fill(~candidates, 0.0)
        if reduce == "mean":
            values = matched.sum(dim=1) / candidates.sum(dim=1).clamp_min(1)
        elif matched.shape[1]:
            values = matched.max(dim=1).values
        else:
            values = matched.sum(dim=1)
        output[img_idx, valid_indices] = values
    return output
