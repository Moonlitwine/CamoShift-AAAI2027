from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from kornia.metrics import ssim as kornia_ssim
from torch.utils.checkpoint import checkpoint


def total_variation_loss(patch: torch.Tensor) -> torch.Tensor:
    diff_h = torch.pow(patch[:, :, 1:, :] - patch[:, :, :-1, :], 2)
    diff_w = torch.pow(patch[:, :, :, 1:] - patch[:, :, :, :-1], 2)
    return torch.mean(torch.sqrt(diff_h[:, :, :, :-1] + diff_w[:, :, :-1, :] + 1e-8))


class VGGFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        vgg19 = tv_models.vgg19(weights=tv_models.VGG19_Weights.DEFAULT).features
        self.style_layers = {"0", "5", "10", "19", "28"}
        self.content_layers = {"21"}
        self.model = vgg19[:29].eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        x = (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)
        style_feats: list[torch.Tensor] = []
        content_feats: list[torch.Tensor] = []
        for name, layer in self.model._modules.items():
            x = layer(x)
            if name in self.style_layers:
                style_feats.append(x)
            if name in self.content_layers:
                content_feats.append(x)
        return style_feats, content_feats


def calc_gram_matrix(tensor: torch.Tensor, norm: str = "chw") -> torch.Tensor:
    b, c, h, w = tensor.size()
    flat = tensor.view(b, c, h * w)
    gram = torch.bmm(flat, flat.transpose(1, 2))
    if norm == "chw":
        return gram / float(c * h * w)
    if norm == "hw":
        return gram / float(h * w)
    if norm == "none":
        return gram
    raise ValueError(f"Unsupported gram_norm '{norm}'; choose from 'chw', 'hw', 'none'")


def advcam_style_loss(
    patch_rgb: torch.Tensor,
    style_image: torch.Tensor,
    extractor: VGGFeatureExtractor,
    gram_norm: str = "chw",
) -> torch.Tensor:
    if patch_rgb.shape[-2:] != style_image.shape[-2:]:
        style_image = F.interpolate(
            style_image, size=patch_rgb.shape[-2:], mode="bilinear", align_corners=False
        )
    patch_styles, _ = extractor(patch_rgb)
    with torch.no_grad():
        target_styles, _ = extractor(style_image)

    loss = patch_rgb.new_zeros(())
    for pf, tf in zip(patch_styles, target_styles):
        loss = loss + F.l1_loss(
            calc_gram_matrix(pf, norm=gram_norm),
            calc_gram_matrix(tf, norm=gram_norm),
        )
    return loss


def advcam_content_loss(
    patch_rgb: torch.Tensor,
    host_crops: torch.Tensor,
    extractor: VGGFeatureExtractor,
) -> torch.Tensor:
    if patch_rgb.shape[-2:] != host_crops.shape[-2:]:
        host_crops = F.interpolate(
            host_crops, size=patch_rgb.shape[-2:], mode="bilinear", align_corners=False
        )
    if patch_rgb.shape[0] == 1 and host_crops.shape[0] > 1:
        patch_rgb = patch_rgb.expand(host_crops.shape[0], -1, -1, -1)
    _, patch_contents = extractor(patch_rgb)
    with torch.no_grad():
        _, target_contents = extractor(host_crops)

    loss = patch_rgb.new_zeros(())
    for pc, tc in zip(patch_contents, target_contents):
        loss = loss + F.l1_loss(pc, tc)
    return loss


def color_consistency_loss(patch_rgb: torch.Tensor, host_crops: torch.Tensor) -> torch.Tensor:
    mu_p = patch_rgb.mean(dim=(2, 3))
    sigma_p = patch_rgb.std(dim=(2, 3), unbiased=False)
    mu_h = host_crops.mean(dim=(2, 3))
    sigma_h = host_crops.std(dim=(2, 3), unbiased=False)
    return ((mu_p - mu_h).abs().sum(dim=1) + (sigma_p - sigma_h).abs().sum(dim=1)).mean()


def patch_ssim_score(
    patch_rgb: torch.Tensor, host_crops: torch.Tensor, window_size: int = 11
) -> torch.Tensor:
    if patch_rgb.shape[-2:] != host_crops.shape[-2:]:
        host_crops = F.interpolate(
            host_crops, size=patch_rgb.shape[-2:], mode="bilinear", align_corners=False
        )
    if patch_rgb.shape[0] == 1 and host_crops.shape[0] > 1:
        patch_rgb = patch_rgb.expand(host_crops.shape[0], -1, -1, -1)
    return kornia_ssim(patch_rgb, host_crops, window_size=window_size).mean()


def patch_lpips_distance(
    patch_rgb: torch.Tensor, host_crops: torch.Tensor, lpips_model: nn.Module | None
) -> torch.Tensor:
    if lpips_model is None:
        return patch_rgb.new_zeros(())
    if patch_rgb.shape[-2:] != host_crops.shape[-2:]:
        host_crops = F.interpolate(
            host_crops, size=patch_rgb.shape[-2:], mode="bilinear", align_corners=False
        )
    if patch_rgb.shape[0] == 1 and host_crops.shape[0] > 1:
        patch_rgb = patch_rgb.expand(host_crops.shape[0], -1, -1, -1)
    return lpips_model(patch_rgb * 2.0 - 1.0, host_crops * 2.0 - 1.0).mean()


@torch.no_grad()
def extract_host_object_crops(
    imgs_rgb: torch.Tensor,
    boxes_xyxy_px: torch.Tensor,
    valid_mask: torch.Tensor,
    out_size: tuple[int, int],
) -> torch.Tensor:
    _, _, img_h, img_w = imgs_rgb.shape
    patch_h, patch_w = int(out_size[0]), int(out_size[1])
    crops: list[torch.Tensor] = []

    for img_idx, obj_idx in torch.nonzero(valid_mask, as_tuple=False).tolist():
        x1, y1, x2, y2 = boxes_xyxy_px[img_idx, obj_idx]
        ix1 = int(max(0, min(img_w - 1, torch.floor(x1).item())))
        iy1 = int(max(0, min(img_h - 1, torch.floor(y1).item())))
        ix2 = int(max(1, min(img_w, torch.ceil(x2).item())))
        iy2 = int(max(1, min(img_h, torch.ceil(y2).item())))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        crop = imgs_rgb[img_idx : img_idx + 1, :, iy1:iy2, ix1:ix2]
        crops.append(
            F.interpolate(crop, size=(patch_h, patch_w), mode="bilinear", align_corners=False)
        )

    if not crops:
        return imgs_rgb.new_empty((0, 3, patch_h, patch_w))
    return torch.cat(crops, dim=0)


class SCMLossComputer:
    def __init__(
        self,
        *,
        style_tensor: torch.Tensor,
        device: torch.device,
        lpips_model: nn.Module | None = None,
        gram_norm: str = "chw",
        host_chunk: int = 4,
    ):
        if style_tensor.ndim != 4 or style_tensor.shape[:2] != (1, 3):
            raise ValueError("style_tensor must have shape [1, 3, H, W]")
        self.device = device
        self.style_tensor = style_tensor.detach().to(device)
        self.extractor = VGGFeatureExtractor().to(device).eval()
        self.lpips_model = lpips_model
        self.gram_norm = str(gram_norm)
        self.host_chunk = max(1, int(host_chunk))
        self._style_cache_key = None
        self._style_grams: tuple[torch.Tensor, ...] | None = None

    def _get_target_style_grams(self, patch: torch.Tensor) -> tuple[torch.Tensor, ...]:
        key = (str(patch.device), patch.dtype, tuple(patch.shape[-2:]), self.gram_norm)
        if key != self._style_cache_key:
            style = self.style_tensor.to(device=patch.device, dtype=patch.dtype)
            if style.shape[-2:] != patch.shape[-2:]:
                style = F.interpolate(
                    style, size=patch.shape[-2:], mode="bilinear", align_corners=False
                )
            with torch.no_grad():
                style_feats, _ = self.extractor(style)
                self._style_grams = tuple(
                    calc_gram_matrix(f, norm=self.gram_norm).detach() for f in style_feats
                )
            self._style_cache_key = key
        return self._style_grams

    @staticmethod
    def _checkpointed(fn, patch: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and patch.requires_grad:
            return checkpoint(fn, patch, chunk, use_reentrant=False, preserve_rng_state=True)
        return fn(patch, chunk)

    def compute(
        self,
        patch_rgb_hat: torch.Tensor,
        host_crops: torch.Tensor,
        *,
        compute_camouflage: bool = True,
    ) -> dict[str, torch.Tensor]:
        tv = total_variation_loss(patch_rgb_hat)
        zero = patch_rgb_hat.new_zeros(())
        if not compute_camouflage or host_crops.shape[0] == 0:
            return {
                "tv": tv,
                "style": zero,
                "content": zero,
                "color": zero,
                "ssim": zero,
                "lpips": zero,
            }

        hosts = host_crops
        if hosts.shape[-2:] != patch_rgb_hat.shape[-2:]:
            hosts = F.interpolate(
                hosts, size=patch_rgb_hat.shape[-2:], mode="bilinear", align_corners=False
            )
        count = int(hosts.shape[0])

        patch_styles, patch_contents = self.extractor(patch_rgb_hat)
        target_grams = self._get_target_style_grams(patch_rgb_hat)
        style_loss = patch_rgb_hat.new_zeros(())
        for pf, tg in zip(patch_styles, target_grams):
            style_loss = style_loss + F.l1_loss(calc_gram_matrix(pf, norm=self.gram_norm), tg)

        content_loss = patch_rgb_hat.new_zeros(())
        ssim_loss = patch_rgb_hat.new_zeros(())

        use_fast_lpips = (
            self.lpips_model is not None
            and hasattr(self.lpips_model, "net")
            and hasattr(self.lpips_model, "lins")
            and not getattr(self.lpips_model, "spatial", False)
        )
        lpips_sum_f1 = None
        lpips_sum_f1_sq = None
        lpips_feats0 = None
        lpips_loss = patch_rgb_hat.new_zeros(())

        if use_fast_lpips:
            import lpips as lpips_pkg

            lp = self.lpips_model
            in0 = patch_rgb_hat * 2.0 - 1.0
            in0_scaled = lp.scaling_layer(in0) if lp.version == "0.1" else in0
            outs0 = lp.net.forward(in0_scaled)
            lpips_feats0 = [lpips_pkg.normalize_tensor(outs0[k]) for k in range(lp.L)]
            lpips_sum_f1 = [
                torch.zeros_like(f0, memory_format=torch.contiguous_format).detach()
                for f0 in lpips_feats0
            ]
            lpips_sum_f1_sq = [
                torch.zeros_like(f0, memory_format=torch.contiguous_format).detach()
                for f0 in lpips_feats0
            ]

        for start in range(0, count, self.host_chunk):
            chunk = hosts[start : start + self.host_chunk]
            chunk_n = len(chunk)
            weight = chunk_n / float(count)

            with torch.no_grad():
                _, target_contents = self.extractor(chunk)
            chunk_cnt = patch_rgb_hat.new_zeros(())
            for pc, tc in zip(patch_contents, target_contents):
                chunk_cnt = chunk_cnt + self._checkpointed(
                    lambda p_feat, t_feat: F.l1_loss(
                        p_feat.expand(t_feat.shape[0], -1, -1, -1), t_feat
                    ),
                    pc,
                    tc,
                )
            content_loss = content_loss + weight * chunk_cnt

            def _ssim_loss_fn(p, h):
                return 1.0 - patch_ssim_score(p, h)

            ssim_loss = ssim_loss + weight * self._checkpointed(_ssim_loss_fn, patch_rgb_hat, chunk)

            if use_fast_lpips:
                with torch.no_grad():
                    in1 = chunk * 2.0 - 1.0
                    in1_scaled = lp.scaling_layer(in1) if lp.version == "0.1" else in1
                    outs1 = lp.net.forward(in1_scaled)
                    for k in range(lp.L):
                        f1 = lpips_pkg.normalize_tensor(outs1[k])
                        lpips_sum_f1[k].add_(f1.sum(dim=0, keepdim=True))
                        lpips_sum_f1_sq[k].add_((f1 * f1).sum(dim=0, keepdim=True))
            elif self.lpips_model is not None:

                def _lpips_loss_fn(p, h):
                    return patch_lpips_distance(p, h, self.lpips_model)

                lpips_loss = lpips_loss + weight * self._checkpointed(
                    _lpips_loss_fn, patch_rgb_hat, chunk
                )

        if use_fast_lpips:
            lp = self.lpips_model
            inv_count = 1.0 / float(count)
            for k in range(lp.L):
                f0 = lpips_feats0[k]
                mean_f1 = lpips_sum_f1[k] * inv_count
                mean_f1_sq = lpips_sum_f1_sq[k] * inv_count
                expected_diff_sq = (f0 * f0 - 2.0 * f0 * mean_f1 + mean_f1_sq).clamp_min(0.0)
                if lp.lpips:
                    layer_val = lp.lins[k](expected_diff_sq).mean(dim=(2, 3), keepdim=True)
                else:
                    layer_val = expected_diff_sq.sum(dim=1, keepdim=True).mean(
                        dim=(2, 3), keepdim=True
                    )
                lpips_loss = lpips_loss + layer_val.mean()

        color_loss = color_consistency_loss(patch_rgb_hat, hosts)

        return {
            "tv": tv,
            "style": style_loss,
            "content": content_loss,
            "color": color_loss,
            "ssim": ssim_loss,
            "lpips": lpips_loss,
        }
