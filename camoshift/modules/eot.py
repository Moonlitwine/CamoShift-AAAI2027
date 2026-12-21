from __future__ import annotations

import math

import kornia.augmentation as K
import torch
import torch.nn as nn


class SynchronizedEOT(nn.Module):
    def __init__(self, eot_cfg: dict | None = None):
        super().__init__()
        cfg = eot_cfg or {}
        self.enabled = bool(cfg.get("enabled", True))

        rot_deg = float(cfg.get("rotation_deg", 15.0))
        rot_p = float(cfg.get("rotation_p", 0.8))
        shear = cfg.get("shear_range", 0.0)
        if isinstance(shear, (tuple, list)):
            low, high = map(float, shear)
        else:
            low, high = -float(shear), float(shear)
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError("shear_range must be a non-negative magnitude or two ordered bounds")
        shear_deg = tuple(math.degrees(math.atan(v)) for v in (low, high))
        scale_range = tuple(float(v) for v in cfg.get("scale_range", [0.8, 1.2]))
        translate = tuple(float(v) for v in cfg.get("translate", [0.1, 0.1]))
        affine_p = float(cfg.get("affine_p", 0.8))

        blur_k = int(cfg.get("blur_kernel", 5))
        blur_sigma = tuple(float(v) for v in cfg.get("blur_sigma", [0.1, 2.0]))
        blur_p = float(cfg.get("blur_p", 0.5))

        bright_p = float(cfg.get("brightness_p", 0.5))
        bright_rough = tuple(float(v) for v in cfg.get("brightness_roughness", [0.1, 0.5]))

        self.geometric = nn.Sequential(
            K.RandomRotation(degrees=rot_deg, p=rot_p),
            K.RandomAffine(
                degrees=0.0,
                shear=shear_deg * 2 if low or high else None,
                scale=scale_range,
                translate=translate,
                p=affine_p,
            ),
        )
        self.blur = (
            K.RandomGaussianBlur(kernel_size=(blur_k, blur_k), sigma=blur_sigma, p=blur_p)
            if blur_p > 0.0 and blur_k >= 3
            else None
        )
        self.rgb_photometric = (
            K.RandomPlasmaBrightness(roughness=bright_rough, p=bright_p) if bright_p > 0.0 else None
        )

    def forward(
        self,
        patch_rgb: torch.Tensor,
        patch_ir: torch.Tensor | None,
        patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if not self.enabled:
            return (
                patch_rgb.clamp(0.0, 1.0),
                None if patch_ir is None else patch_ir.clamp(0.0, 1.0),
                patch_mask.clamp(0.0, 1.0),
            )

        if patch_ir is not None:
            joint = torch.cat([patch_rgb, patch_ir, patch_mask], dim=1)
            warped = self.geometric(joint)
            rgb_w = warped[:, :3]
            ir_w = warped[:, 3:4]
            mask_w = warped[:, 4:5]
        else:
            joint = torch.cat([patch_rgb, patch_mask], dim=1)
            warped = self.geometric(joint)
            rgb_w = warped[:, :3]
            ir_w = None
            mask_w = warped[:, 3:4]

        if self.blur is not None:
            if ir_w is not None:
                blurred = self.blur(torch.cat([rgb_w, ir_w], dim=1))
                rgb_w = blurred[:, :3]
                ir_w = blurred[:, 3:4]
            else:
                rgb_w = self.blur(rgb_w)

        if self.rgb_photometric is not None:
            rgb_w = self.rgb_photometric(rgb_w)

        rgb_w = rgb_w.clamp(0.0, 1.0)
        if ir_w is not None:
            ir_w = ir_w.clamp(0.0, 1.0)
        mask_w = mask_w.clamp(0.0, 1.0)
        return rgb_w, ir_w, mask_w
