from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def patch_bounds(
    box: torch.Tensor,
    img_w: int,
    img_h: int,
    scale_ratio: float,
    placement_y_ratio: float,
    legacy_rounding: bool = False,
) -> tuple[int, int, int, int] | None:
    cx, cy, w, h = box.detach().tolist() if torch.is_tensor(box) else box
    obj_w, obj_h = w * img_w, h * img_h
    x1, y1 = (cx - w / 2.0) * img_w, (cy - h / 2.0) * img_h
    x2, y2 = (cx + w / 2.0) * img_w, (cy + h / 2.0) * img_h
    side = int(min(obj_w, obj_h) * scale_ratio)
    if legacy_rounding:
        if min(obj_w, obj_h) <= 1.0 or side < 1:
            return None
    elif (
        int(min(img_w, x2)) <= int(max(0, x1))
        or int(min(img_h, y2)) <= int(max(0, y1))
        or scale_ratio <= 0
    ):
        return None
    side = min(img_w, img_h, max(1, side))
    x = max(0, min(int(x1 + (obj_w - side) / 2.0), img_w - side))
    y = max(0, min(int(y1 + (obj_h - side) * placement_y_ratio), img_h - side))
    return x, y, x + side, y + side


class PatchManager(nn.Module):
    def __init__(self, patch_cfg: dict, adapter: nn.Module | None, device: torch.device):
        super().__init__()
        self.size = int(patch_cfg.get("size", 300))
        self.scale_ratio = float(patch_cfg.get("scale_ratio", 0.5))
        self.placement_y_ratio = float(patch_cfg.get("placement_y_ratio", 0.2))
        self.legacy_rounding = bool(patch_cfg.get("legacy_rounding", False))
        self.fixed_alpha = bool(patch_cfg.get("fixed_alpha", True))
        if not (0 < self.scale_ratio <= 1 and 0 <= self.placement_y_ratio <= 1):
            raise ValueError("Expected patch scale in (0,1] and placement in [0,1]")
        self.init_alpha = float(patch_cfg.get("init_alpha", 1.0))
        self.adapter = adapter

        init_rgb = torch.rand(1, 3, self.size, self.size, device=device)
        self.patch_rgb = nn.Parameter(init_rgb)

        init_mask = torch.full((1, 1, self.size, self.size), self.init_alpha, device=device)
        if self.fixed_alpha:
            self.register_buffer("patch_alpha_buf", init_mask)
            self.patch_alpha_param = None
        else:
            self.patch_alpha_buf = None
            self.patch_alpha_param = nn.Parameter(init_mask)

    @property
    def patch_alpha(self) -> torch.Tensor:
        return self.patch_alpha_buf if self.fixed_alpha else self.patch_alpha_param

    def trainable_parameters(self) -> list[nn.Parameter]:
        params = [self.patch_rgb]
        if not self.fixed_alpha and self.patch_alpha_param is not None:
            params.append(self.patch_alpha_param)
        return params

    @torch.no_grad()
    def clamp_(self) -> None:
        self.patch_rgb.clamp_(0.0, 1.0)
        if not self.fixed_alpha and self.patch_alpha_param is not None:
            self.patch_alpha_param.clamp_(0.0, 1.0)

    def export_rgba(self) -> torch.Tensor:
        return torch.cat([self.patch_rgb.detach(), self.patch_alpha.detach()], dim=1).cpu()

    @torch.no_grad()
    def load_patch_tensor(self, tensor: torch.Tensor) -> None:
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4 or tensor.shape[1] not in (3, 4):
            raise ValueError(f"Expected [1, 3|4, H, W] patch tensor, got {tuple(tensor.shape)}")
        if tuple(tensor.shape[-2:]) != (self.size, self.size):
            tensor = F.interpolate(
                tensor.float(),
                size=(self.size, self.size),
                mode="bilinear",
                align_corners=False,
            )
        tensor = tensor.to(device=self.patch_rgb.device, dtype=self.patch_rgb.dtype)
        self.patch_rgb.copy_(tensor[:, :3].clamp(0.0, 1.0))
        if tensor.shape[1] == 4:
            alpha = tensor[:, 3:4].clamp(0.0, 1.0)
            if self.fixed_alpha:
                self.patch_alpha_buf.copy_(alpha)
            else:
                self.patch_alpha_param.copy_(alpha)

    def get_patch_components(
        self, *, use_ir_adapter: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        rgb = self.patch_rgb
        alpha = self.patch_alpha
        if not use_ir_adapter:
            return rgb, None, alpha
        if self.adapter is None:
            raise RuntimeError("use_ir_adapter=True requires a loaded RGB2IRAdapter.")
        patch_ir = self.adapter(rgb)
        return rgb, patch_ir, alpha

    def apply_patch(
        self,
        images: torch.Tensor,
        boxes_norm_cxcywh: torch.Tensor,
        num_objs: torch.Tensor,
        content: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        patched = images.clone()
        batch_size, _, img_h, img_w = images.shape
        patch_stack = torch.cat([content, alpha], dim=1)

        for img_idx in range(batch_size):
            count = int(num_objs[img_idx].item())
            for obj_idx in range(count):
                bounds = patch_bounds(
                    boxes_norm_cxcywh[img_idx, obj_idx],
                    img_w,
                    img_h,
                    self.scale_ratio,
                    self.placement_y_ratio,
                    self.legacy_rounding,
                )
                if bounds is None:
                    continue
                paste_x, paste_y, end_x, end_y = bounds
                target_size = end_x - paste_x
                resized = F.interpolate(
                    patch_stack,
                    size=(target_size, target_size),
                    mode="bilinear",
                    align_corners=False,
                )
                patch_content = resized[:, :-1]
                patch_mask = resized[:, -1:].clamp(0.0, 1.0)

                background = patched[
                    img_idx : img_idx + 1,
                    :,
                    paste_y:end_y,
                    paste_x:end_x,
                ].clone()
                if background.shape[-2:] != (target_size, target_size):
                    continue

                blended = patch_mask * patch_content + (1.0 - patch_mask) * background
                patched[
                    img_idx,
                    :,
                    paste_y:end_y,
                    paste_x:end_x,
                ] = blended[0]

        return patched
