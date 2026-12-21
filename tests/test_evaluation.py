from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml
from PIL import Image
from torchmetrics.detection.mean_ap import MeanAveragePrecision

import evaluate
from camoshift.eval.metrics import ASRAccumulator, PaperMetrics, StealthAccumulator
from camoshift.modules import (
    OffsetGeneratorPerObject,
    PatchManager,
    bboxes_norm_to_xyxy_px,
    compute_valid_mask,
)
from camoshift.modules.patch_manager import patch_bounds
from evaluate import _detect_como, _extract_map_dict, _load_generator_state, _paper_labels


class ComoEvaluationTests(unittest.TestCase):
    def test_paired_inputs_and_class_aware_nms(self):
        rgb = torch.zeros(2, 3, 16, 16)
        ir = torch.ones_like(rgb)
        raw = torch.zeros(2, 9, 10, dtype=torch.float16)
        raw[0, :6, :4] = torch.tensor(
            [
                [4, 4, 4, 4, 0.875, 0],
                [6, 4, 4, 4, 0.750, 0],
                [4, 4, 4, 4, 0, 0.625],
                [12, 4, 4, 4, 0.500, 0],
            ]
        ).T
        victim = Mock()
        victim.run.return_value = ((raw, []), {})

        first, second = _detect_como(victim, rgb, ir, conf=0.5, iou=0.3)

        victim.run.assert_called_once_with(rgb, ir)
        expected = torch.tensor([[2, 2, 6, 6, 0.875, 0], [2, 2, 6, 6, 0.625, 1]])
        torch.testing.assert_close(first, expected)
        self.assertEqual(second.shape, (0, 6))

    def test_rejects_missing_batch_item(self):
        rgb = torch.zeros(2, 3, 16, 16)
        victim = Mock()
        victim.run.return_value = ((torch.zeros(1, 9, 10), []), {})
        with self.assertRaises(ValueError):
            _detect_como(victim, rgb, torch.ones_like(rgb), conf=0.5, iou=0.3)

    def test_rejects_invalid_generator_states(self):
        for state in (None, {}, {"mlp.0.weight": torch.tensor([float("nan")])}):
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "OSDM"):
                _load_generator_state({"generator_state_dict": state}, None)

    def test_generator_metadata_follows_selected_weights(self):
        state = OffsetGeneratorPerObject(roi_dim=4, hidden_dim=8).state_dict()
        checkpoint = {"generator_state_dict": state}
        disabled = {**checkpoint, "ablation": {"use_osdm": False}}
        self.assertIs(_load_generator_state(checkpoint, None), state)
        with self.assertRaisesRegex(ValueError, "disabled"):
            _load_generator_state(disabled, None)
        with self.assertRaisesRegex(ValueError, "disabled"):
            _load_generator_state(
                {**checkpoint, "config": {"ablation": disabled["ablation"]}}, None
            )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "head.pth"
            for weights in (state, {**checkpoint, "ablation": {"use_osdm": True}}):
                torch.save(weights, path)
                torch.testing.assert_close(_load_generator_state(disabled, path), state)
            torch.save(disabled, path)
            with self.assertRaisesRegex(ValueError, "disabled"):
                _load_generator_state(checkpoint, path)

    def test_undefined_per_class_ap_is_omitted_but_zero_is_retained(self):
        boxes = torch.tensor([[1.0, 1.0, 3.0, 3.0], [5.0, 5.0, 7.0, 7.0]])
        preds = [dict(boxes=boxes, labels=torch.tensor([0, 1]), scores=torch.tensor([0.9, 0.8]))]
        targets = [dict(boxes=boxes, labels=torch.tensor([0, 2]))]
        metric = MeanAveragePrecision(class_metrics=True)
        ap50 = MeanAveragePrecision(iou_thresholds=[0.5], class_metrics=True)
        for scorer in (metric, ap50):
            scorer.update(preds, targets)
        names = {0: "car", 1: "truck", 2: "bus"}
        result = _extract_map_dict(metric.compute(), names, ap50.compute())
        self.assertEqual(result["per_class_AP50"], {"car": 100.0, "bus": 0.0})
        self.assertEqual(result["mAP50"], 50.0)

    def test_undefined_split_ap_raises(self):
        scores = {key: torch.tensor(-1.0) for key in ("map_50", "map_75", "map")}
        with self.assertRaisesRegex(ValueError, "undefined"):
            _extract_map_dict(scores)


class MetricTests(unittest.TestCase):
    def test_zero_denom(self):
        metrics = ASRAccumulator([0.5])
        for scope in metrics.compute().values():
            self.assertIsNone(scope["conf_0.50"]["strict_asr_percent"])

    def test_legacy_rounding(self):
        tiny = torch.tensor([0.5, 0.5, 1.984 / 640, 1.28 / 640])
        args = (tiny, 640, 640, 0.5, 0.2)
        self.assertIsNone(patch_bounds(*args, legacy_rounding=True))
        x, y, x2, y2 = patch_bounds(*args)
        self.assertEqual((x2 - x, y2 - y), (1, 1))

    def test_top50(self):
        with TemporaryDirectory() as temp:
            f = Path(temp) / "test.txt"
            f.write_text(
                "".join(f"{k % 5} {k / 100} 0.5 0.1 0.1\n" for k in range(51))
                + "4 0.2 0.5 0.3 0.3\n"
            )
            e = dict(label_path=f, label_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            _paper_labels(SimpleNamespace(entries=[e]))
            self.assertEqual(len(e["class_ids"]), 50)
            self.assertEqual(e["class_ids"][0], 4)
            self.assertEqual(e["boxes_norm_cxcywh"][-1][0], 0.48)

    def test_asr_confidence_endpoints_and_shift(self):
        with TemporaryDirectory() as temp:
            m = PaperMetrics(Path(temp) / "data.jsonl.gz")
            boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0], [0.0, 5.0, 2.0, 7.0]]])
            c = [torch.tensor([[0.0, 0.0, 2.0, 2.0, 0.25, 4.0], [0.0, 5.0, 2.0, 7.0, 0.5, 2.0]])]
            p = [torch.tensor([[5.0, 0.0, 7.0, 2.0, 0.5, 3.0]])]
            m.update(
                ["sample"],
                c,
                p,
                boxes,
                boxes + torch.tensor([5.0, 0.0, 5.0, 0.0]),
                torch.zeros((1, 2), dtype=torch.long),
                torch.tensor([2]),
                torch.ones((1, 2), dtype=torch.bool),
            )
            m.close()
            out = m.compute()
            self.assertEqual(out["metrics"]["strict_asr_pct"], 50.0)
            self.assertEqual(out["metrics"]["attacked_map50_pct"], 0.0)
            self.assertEqual(out["strict_asr_by_confidence"][0]["shifted_only"], 1)
            self.assertEqual(out["strict_asr_by_confidence"][1]["clean_hits"], 1)
            self.assertEqual(out["strict_asr_by_confidence"][3]["strict_asr_pct"], None)


class MeanDistance(torch.nn.Module):
    def forward(self, a, b):
        return (a - b).abs().flatten(1).mean(1)


class ProtocolTests(unittest.TestCase):
    def test_flags_require_legacy_mode_and_valid_cutoffs(self):
        for argv in (
            ["--strict-clean-conf", "0.3"],
            ["--strict-attacked-conf", "0.6"],
            ["--legacy-eval", "--strict-clean-conf", "0.01"],
            ["--legacy-eval", "--strict-attacked-conf", "1.1"],
            ["--paper-eval", "--strict-attacked-conf", "nan"],
        ):
            with (
                self.subTest(argv=argv),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                evaluate.parse_args(argv)

    def test_evaluation_protocols(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for modality in ("visible", "infrared", "labels"):
                (root / modality / "val").mkdir(parents=True)
            for modality in ("visible", "infrared"):
                Image.new("RGB", (32, 32)).save(root / modality / "val" / "sample.png")
            (root / "labels" / "val" / "sample.txt").write_text("0 0.5 0.5 0.5 0.5\n")
            cfg = yaml.safe_load((evaluate.PROJECT_ROOT / "config.yaml").read_text())
            cfg["experiment"]["device"] = "cpu"
            cfg["data"].update(root=str(root), img_size=32, manifests={})
            cfg["eval"].update(num_workers=0, compute_stealth=True)
            cfg["patch"].update(size=8, scale_ratio=0.5)
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            torch.save(torch.ones(1, 4, 8, 8), root / "patch.pth")

            def run(name, *options):
                clean = torch.zeros(1, 9, 10)
                clean[0, :5, 0] = torch.tensor([16, 16, 16, 16, 0.30])
                attacked = clean.clone()
                attacked[0, 4, 0] = 0.40
                detector = Mock(pyramid_strides=(8, 16, 32))
                detector.probe_roi_dim.return_value = (16, None)
                detector.run.side_effect = [(clean, {}), (attacked, {})]
                argv = [
                    "evaluate.py",
                    "--config",
                    str(root / "config.yaml"),
                    "--split",
                    "val",
                    "--mode",
                    "rgb_only",
                    "--patch-weights",
                    str(root / "patch.pth"),
                    "--save-vis",
                    "0",
                    "--output-dir",
                    str(root / name),
                    *options,
                ]
                fake_lpips = SimpleNamespace(LPIPS=Mock(return_value=MeanDistance()))
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(evaluate, "load_como_victim", return_value=detector),
                    patch.object(evaluate, "tqdm", side_effect=lambda batches, **_: batches),
                    patch.dict(sys.modules, {"lpips": fake_lpips}),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                ):
                    evaluate.main()
                return json.loads((root / name / "eval_results.json").read_text())

            default = run("default", "--paper-eval")
            protocol = default["protocol"]
            self.assertEqual(protocol["name"], "legacy")
            self.assertTrue(default["legacy_rounding"])
            self.assertEqual(protocol["strict_clean_conf"], 0.25)
            self.assertEqual(protocol["strict_attacked_conf"], 0.50)
            primary = default["strict_asr_by_confidence"][0]
            self.assertEqual(primary["clean_conf"], protocol["strict_clean_conf"])
            self.assertEqual(primary["attacked_conf"], protocol["strict_attacked_conf"])
            self.assertEqual(default["metrics"]["strict_asr_pct"], 100.0)
            self.assertEqual(default["patch_weights"], "patch.pth")
            self.assertEqual(default["stealth"]["patch_region"]["lpips"], 2.0)
            self.assertLess(default["stealth"]["gt_box"]["lpips"], 2.0)
            self.assertEqual(
                default["stealth"]["patched_object_region"], default["stealth"]["gt_box"]
            )

            custom = run(
                "custom",
                "--legacy-eval",
                "--strict-clean-conf",
                "0.3",
                "--strict-attacked-conf",
                "0.4",
                "--no-stealth",
            )
            self.assertIsNone(custom["stealth"])
            self.assertEqual(custom["protocol"]["strict_clean_conf"], 0.3)
            self.assertEqual(custom["protocol"]["strict_attacked_conf"], 0.4)
            self.assertEqual(custom["metrics"]["strict_asr_pct"], 0.0)
            self.assertEqual(
                custom["strict_asr_by_confidence"][1:], default["strict_asr_by_confidence"]
            )
            for field in ("clean_map50_pct", "attacked_map50_pct"):
                self.assertEqual(custom["metrics"][field], 100.0)
                self.assertEqual(custom["metrics"][field], default["metrics"][field])
            with gzip.open(root / "custom" / custom["metrics_inputs"], "rt") as stream:
                self.assertAlmostEqual(json.loads(stream.readline())["pred"][0][4], 0.4)

            standard = run("standard", "--no-stealth")
            self.assertFalse(standard["legacy_rounding"])
            self.assertEqual(standard["protocol"]["name"], "standard")
            self.assertEqual(standard["detection_class_aware"]["clean"]["mAP50"], 100.0)

    def test_paste_bounds_include_borders_and_single_pixels(self):
        boxes = torch.tensor([[[0.0, 0.0, 0.5, 0.5], [0.75, 0.75, 0.05, 0.05], [0.5] * 4]])
        counts = torch.tensor([2])
        clean = torch.zeros(1, 3, 32, 32)
        valid = compute_valid_mask(boxes, counts, 32, 32)
        xyxy = bboxes_norm_to_xyxy_px(boxes, 32, 32)
        for legacy in (False, True):
            manager = PatchManager(
                {"size": 8, "scale_ratio": 0.5, "legacy_rounding": legacy},
                None,
                torch.device("cpu"),
            )
            regions = list(evaluate._patch_regions(manager, boxes, counts, 32, 32))
            expected = [(0, 0, 0, 8, 8)]
            if not legacy:
                expected.append((0, 23, 23, 24, 24))
            self.assertEqual(regions, expected)
            adv = manager.apply_patch(
                clean, boxes, counts, torch.ones(1, 3, 8, 8), torch.ones(1, 1, 8, 8)
            )
            scores = StealthAccumulator(MeanDistance(), crop_eval_size=16)
            scores.update(clean, adv, xyxy, valid, crop_chunk=1, patch_regions=regions)
            result = scores.compute()
            self.assertEqual(result["patch_region"]["count"], len(expected))
            self.assertEqual(result["patch_region"]["lpips"], 2.0)
            self.assertLess(result["full_image"]["lpips"], result["gt_box"]["lpips"])

    def test_no_pasted_pixels_has_no_patch_metric(self):
        image = torch.zeros(1, 3, 16, 16)
        scores = StealthAccumulator(None)
        scores.update(image, image, torch.zeros(1, 1, 4), torch.tensor([[False]]))
        result = scores.compute()
        self.assertEqual(result["patch_region"], {"count": 0, "ssim": None, "lpips": None})
        self.assertIsNone(result["full_image"]["lpips"])
        self.assertAlmostEqual(result["full_image"]["ssim"], 1.0, places=4)
