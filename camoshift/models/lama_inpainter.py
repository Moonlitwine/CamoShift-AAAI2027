from __future__ import annotations

import sys
from pathlib import Path

import cv2
import torch
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms


class LaMaInpainter:
    def __init__(
        self,
        *,
        lama_source: str | Path,
        lama_config: str | Path,
        lama_weights: str | Path,
        device: str | torch.device = "cuda",
    ):
        self.device = torch.device(device)
        source_root = Path(lama_source).expanduser().resolve()
        config_path = Path(lama_config).expanduser().resolve()
        ckpt_path = Path(lama_weights).expanduser().resolve()

        if not (source_root / "saicinpainting").is_dir():
            raise FileNotFoundError(f"LaMa saicinpainting source not found under {source_root}")
        if not config_path.is_file() or not ckpt_path.is_file():
            raise FileNotFoundError(f"LaMa config/weights missing: {config_path}, {ckpt_path}")

        saved_models = {
            k: v for k, v in sys.modules.items() if k == "models" or k.startswith("models.")
        }
        for key in saved_models:
            del sys.modules[key]

        source_str = str(source_root)
        added_path = False
        if source_str not in sys.path:
            sys.path.insert(0, source_str)
            added_path = True

        try:
            from saicinpainting.training.trainers import load_checkpoint

            train_config = OmegaConf.load(str(config_path))
            train_config.training_model.predict_only = True
            train_config.visualizer.kind = "noop"

            model = load_checkpoint(
                train_config,
                str(ckpt_path),
                strict=False,
                map_location=self.device,
            )
            model.to(self.device).eval()
            model.freeze()
            self.model = model
        finally:
            if added_path and source_str in sys.path:
                sys.path.remove(source_str)
            for key in list(sys.modules):
                if key == "models" or key.startswith("models."):
                    del sys.modules[key]
            sys.modules.update(saved_models)

    @torch.no_grad()
    def inpaint_batch(self, images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        if masks.shape != images[:, :1].shape:
            raise ValueError("Expected one binary mask per image with matching spatial dimensions")
        if not masks.any():
            return images.clone()
        result = self.model({"image": images, "mask": masks})
        if "predicted_image" not in result:
            raise KeyError("LaMa forward output missing 'predicted_image'")
        prediction = result["predicted_image"].clamp(0.0, 1.0)
        return torch.where(masks.bool(), prediction, images)


class InpaintBackgroundCache:
    def __init__(
        self,
        *,
        device: str | torch.device,
        lama_source: str | Path,
        lama_config: str | Path,
        lama_weights: str | Path,
        use_cache: bool = True,
        readonly_train_cache_dir: str | Path | None = None,
        local_cache_dir: str | Path | None = None,
        save_on_miss: bool = False,
        max_mem_items: int = 2048,
    ):
        self.device = torch.device(device)
        self.lama_source = lama_source
        self.lama_config = lama_config
        self.lama_weights = lama_weights
        self.use_cache = bool(use_cache)
        self.readonly_train_cache_dir = (
            Path(readonly_train_cache_dir).expanduser().resolve()
            if readonly_train_cache_dir
            else None
        )
        self.local_cache_dir = (
            Path(local_cache_dir).expanduser().resolve() if local_cache_dir else None
        )
        self.save_on_miss = bool(save_on_miss)
        self.max_mem_items = int(max_mem_items)

        if self.save_on_miss and self.local_cache_dir is not None:
            self.local_cache_dir.mkdir(parents=True, exist_ok=True)

        self._mem: dict[str, torch.Tensor] = {}
        self._to_tensor = transforms.ToTensor()
        self._to_pil = transforms.ToPILImage()
        self._inpainter: LaMaInpainter | None = None
        self.stats = {"hits": 0, "misses": 0}

    def _get_inpainter(self) -> LaMaInpainter:
        if self._inpainter is None:
            self._inpainter = LaMaInpainter(
                lama_source=self.lama_source,
                lama_config=self.lama_config,
                lama_weights=self.lama_weights,
                device=self.device,
            )
        return self._inpainter

    def _candidate_paths(self, name: str) -> list[Path]:
        candidates: list[Path] = []
        if self.local_cache_dir is not None and self.local_cache_dir.is_dir():
            for ext in ("png", "jpg", "jpeg"):
                candidates.append(self.local_cache_dir / f"{name}_bg.{ext}")

        if (
            self.readonly_train_cache_dir is not None
            and self.readonly_train_cache_dir.is_dir()
            and name.startswith("train__")
        ):
            stem = name.split("__", 1)[1]
            for ext in ("png", "jpg", "jpeg"):
                candidates.append(self.readonly_train_cache_dir / f"{stem}_bg.{ext}")
                candidates.append(self.readonly_train_cache_dir / f"{stem}.{ext}")
        return candidates

    def _load_cpu_uint8(self, name: str, expected_hw: tuple[int, int]) -> torch.Tensor | None:
        if name in self._mem:
            t = self._mem[name]
            if tuple(t.shape[-2:]) == expected_hw:
                return t

        for path in self._candidate_paths(name):
            if path.is_file():
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if (rgb.shape[0], rgb.shape[1]) != expected_hw:
                        rgb = cv2.resize(
                            rgb, (expected_hw[1], expected_hw[0]), interpolation=cv2.INTER_LINEAR
                        )
                    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
                else:
                    with Image.open(path) as img:
                        img = img.convert("RGB")
                        if img.size != (expected_hw[1], expected_hw[0]):
                            img = img.resize(
                                (expected_hw[1], expected_hw[0]), Image.Resampling.BILINEAR
                            )
                        tensor = (self._to_tensor(img) * 255.0).round().to(torch.uint8)
                if len(self._mem) < self.max_mem_items:
                    self._mem[name] = tensor
                return tensor
        return None

    @torch.no_grad()
    def get_batch(
        self,
        names: list[str],
        imgs_ir: torch.Tensor,
        union_mask: torch.Tensor | None = None,
        *,
        union_mask_fn=None,
    ) -> torch.Tensor:
        if union_mask is None:
            if union_mask_fn is None:
                raise ValueError("Provide union_mask or union_mask_fn to preserve unmasked pixels")
            union_mask = union_mask_fn()
        if union_mask.shape != imgs_ir[:, :1].shape:
            raise ValueError("Expected one binary mask per image with matching spatial dimensions")
        if not union_mask.any():
            return imgs_ir.clone()
        if not self.use_cache:
            self.stats["misses"] += len(names)
            return self._get_inpainter().inpaint_batch(imgs_ir, union_mask)

        expected_hw = (int(imgs_ir.shape[-2]), int(imgs_ir.shape[-1]))
        out = torch.empty_like(imgs_ir)
        missing_idx: list[int] = []
        missing_names: list[str] = []

        for idx, name in enumerate(names):
            cached = self._load_cpu_uint8(name, expected_hw)
            if cached is not None:
                self.stats["hits"] += 1
                out[idx] = cached.to(self.device, non_blocking=True).to(imgs_ir.dtype).div_(255.0)
            else:
                self.stats["misses"] += 1
                missing_idx.append(idx)
                missing_names.append(name)

        if missing_idx:
            computed = self._get_inpainter().inpaint_batch(
                imgs_ir[missing_idx], union_mask[missing_idx]
            )
            for local_i, (batch_i, name) in enumerate(zip(missing_idx, missing_names)):
                bg_f = computed[local_i].detach().clamp(0.0, 1.0)
                out[batch_i] = bg_f
                bg_u8 = (bg_f.cpu() * 255.0).round().to(torch.uint8)
                if len(self._mem) < self.max_mem_items:
                    self._mem[name] = bg_u8
                if self.save_on_miss and self.local_cache_dir is not None:
                    self._to_pil(bg_f.cpu()).save(self.local_cache_dir / f"{name}_bg.png")

        return torch.where(union_mask.bool(), out, imgs_ir)
