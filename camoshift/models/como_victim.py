from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch


def load_native_como_yolo(como_root: str | Path):
    root = Path(como_root).expanduser().resolve()
    package_dir = root / "ultralytics"
    if not (package_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"Native COMO ultralytics package not found at {package_dir}")

    for name in list(sys.modules):
        if name == "ultralytics" or name.startswith("ultralytics."):
            del sys.modules[name]

    root_str = str(root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)

    module = importlib.import_module("ultralytics")
    origin = Path(module.__file__).resolve()
    if root not in origin.parents:
        raise RuntimeError(f"Resolved ultralytics from {origin}, expected inside COMO root {root}")
    return module.YOLO


def unwrap_prediction_tensor(predictions) -> torch.Tensor:
    if torch.is_tensor(predictions):
        return predictions
    if isinstance(predictions, (tuple, list)) and predictions:
        return unwrap_prediction_tensor(predictions[0])
    if isinstance(predictions, dict):
        for key in ("predictions", "prediction", "preds", "output"):
            if key in predictions:
                return unwrap_prediction_tensor(predictions[key])
    raise TypeError(f"Unsupported COMO prediction output type: {type(predictions)!r}")


def _first_4d_tensor(value) -> torch.Tensor | None:
    if torch.is_tensor(value) and value.dim() == 4:
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _first_4d_tensor(item)
            if found is not None:
                return found
    return None


class NativeCOMOVictim:
    def __init__(
        self,
        detector: torch.nn.Module,
        *,
        visible_layers: tuple[int, ...] = (4, 6, 9),
        infrared_layers: tuple[int, ...] = (14, 16, 19),
        fused_layers: tuple[int, ...] = (29, 32, 35),
        pyramid_strides: tuple[float, ...] = (8.0, 16.0, 32.0),
    ):
        self.detector = detector
        self.visible_layers = tuple(int(i) for i in visible_layers)
        self.infrared_layers = tuple(int(i) for i in infrared_layers)
        self.fused_layers = tuple(int(i) for i in fused_layers)
        self.pyramid_strides = tuple(float(s) for s in pyramid_strides)

        self.layers = getattr(detector, "model", None)
        if self.layers is None:
            raise RuntimeError("COMO detector does not expose `.model` layer list.")
        max_idx = max(*self.visible_layers, *self.infrared_layers)
        if len(self.layers) <= max_idx:
            raise RuntimeError(
                f"Detector has {len(self.layers)} layers, expected index up to {max_idx}."
            )

        self._captured: dict = {}
        self._hooks = []
        for group, indices in (
            ("visible", self.visible_layers),
            ("infrared", self.infrared_layers),
        ):
            for idx in indices:
                self._hooks.append(
                    self.layers[idx].register_forward_hook(self._make_branch_hook(group, idx))
                )

        self.head = self.layers[-1]
        head_sources = tuple(getattr(self.head, "f", ()))
        if head_sources and head_sources != self.fused_layers:
            raise RuntimeError(
                f"COMO Detect head consumes layers {head_sources}, expected {self.fused_layers}"
            )
        self._hooks.append(self.head.register_forward_pre_hook(self._capture_fused_head_input))

    def _make_branch_hook(self, group: str, idx: int):
        def hook(_module, _inputs, output):
            tensor = _first_4d_tensor(output)
            if tensor is None:
                raise RuntimeError(f"COMO layer {idx} did not produce a 4D feature map.")
            self._captured.setdefault(group, {})[idx] = tensor

        return hook

    def _capture_fused_head_input(self, _module, inputs):
        if not inputs:
            return
        value = inputs[0]
        if torch.is_tensor(value):
            value = [value]
        if not isinstance(value, (tuple, list)):
            return
        tensors = tuple(x for x in value if torch.is_tensor(x) and x.dim() == 4)
        if tensors:
            self._captured["fused"] = tensors

    def clear_captured(self) -> None:
        self._captured = {}

    def run(self, visible: torch.Tensor, infrared: torch.Tensor):
        if visible.shape[1] != 3 or infrared.shape[1] != 3:
            raise ValueError(
                f"COMO requires 3-channel RGB and 3-channel IR, got {visible.shape} and {infrared.shape}"
            )
        self._captured = {}
        dual_input = torch.cat([visible, infrared], dim=1)
        predictions = self.detector(dual_input)

        features: dict[str, tuple[torch.Tensor, ...]] = {}
        for group, indices in (
            ("visible", self.visible_layers),
            ("infrared", self.infrared_layers),
        ):
            captured = self._captured.get(group, {})
            missing = [idx for idx in indices if idx not in captured]
            if missing:
                raise RuntimeError(f"Failed to capture COMO {group} layers: {missing}")
            features[group] = tuple(captured[idx] for idx in indices)

        fused = self._captured.get("fused")
        if fused is None or len(fused) != len(self.fused_layers):
            raise RuntimeError("Failed to capture COMO fused P3/P4/P5 head inputs.")
        features["fused"] = fused
        return predictions, features

    @torch.no_grad()
    def probe_roi_dim(
        self, roi_output_size: int, img_size: int = 640, device=None
    ) -> tuple[int, dict]:
        if device is None:
            device = next(self.detector.parameters()).device
        dummy = torch.zeros((1, 3, img_size, img_size), device=device)
        _, features = self.run(dummy, dummy)
        max_channels = max(int(f.shape[1]) for f in features["infrared"])
        roi_dim = max_channels * int(roi_output_size) * int(roi_output_size)
        shapes = {k: [list(f.shape) for f in fs] for k, fs in features.items()}
        self.clear_captured()
        return roi_dim, shapes

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._captured = {}


def load_como_victim(config: dict, device: torch.device) -> NativeCOMOVictim:
    victim_cfg = config["victim"]
    como_root = Path(victim_cfg["root"]).expanduser().resolve()
    weights_path = Path(victim_cfg["weights_path"]).expanduser().resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"COMO checkpoint not found: {weights_path}")

    YOLO = load_native_como_yolo(como_root)
    wrapper = YOLO(str(weights_path))
    detector = wrapper.model.to(device).eval()
    for param in detector.parameters():
        param.requires_grad_(False)

    return NativeCOMOVictim(
        detector,
        visible_layers=tuple(victim_cfg.get("visible_layers", [4, 6, 9])),
        infrared_layers=tuple(victim_cfg.get("infrared_layers", [14, 16, 19])),
        fused_layers=tuple(victim_cfg.get("fused_layers", [29, 32, 35])),
        pyramid_strides=tuple(victim_cfg.get("pyramid_strides", [8.0, 16.0, 32.0])),
    )
