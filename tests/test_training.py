import math
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import kornia.filters as KF
import torch
import yaml

import train_adapter
import train_camoshift
from camoshift.data.cdupatch import PixelBatches
from camoshift.models.lama_inpainter import LaMaInpainter
from camoshift.modules import (
    MultiObjectSynthesis,
    OffsetGeneratorPerObject,
    PatchManager,
    SynchronizedEOT,
    compute_bounded_shifts,
    compute_haradv_loss,
    gather_anchor_conf_for_boxes,
)
from train_camoshift import anchor_options, apply_cli_overrides, parse_args


class AdapterChecks(unittest.TestCase):
    def test_validation_counts_pixels(self):
        pixels = torch.zeros(3, 4)
        pixels[-1, 3] = 1
        batches = PixelBatches(pixels, 2, shuffle=False)
        model = torch.nn.Conv2d(3, 1, 1, bias=False)
        args = (model, batches, torch.nn.MSELoss(), torch.device("cpu"), 2)
        self.assertAlmostEqual(train_adapter.evaluate_adapter(*args), 1 / 3)
        self.assertEqual(train_adapter.evaluate_adapter(*args, max_steps=1), 0.0)
        with self.assertRaisesRegex(RuntimeError, "No validation pixels"):
            train_adapter.evaluate_adapter(*args, max_steps=0)

    def test_empty_runs_preserve_checkpoints(self):
        with TemporaryDirectory() as root:
            dest = Path(root) / "adapter.pth"
            dest.write_bytes(b"existing")
            argv = ["train_adapter.py", "--epochs", "1", "--save-path", str(dest)]
            for option in ("--epochs", "--max-steps", "--batch-size"):
                with (
                    self.subTest(option=option),
                    patch("sys.argv", [*argv, option, "0"]),
                    redirect_stderr(StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    train_adapter.main()
            batch = (torch.zeros(1, 1, 1, 1), torch.zeros(1, 3, 1, 1))
            for split, loaders in (("training", ([], [batch])), ("validation", ([batch], []))):
                with (
                    self.subTest(split=split),
                    patch("sys.argv", argv),
                    patch.object(train_adapter, "build_dataloader", side_effect=loaders),
                    redirect_stderr(StringIO()),
                    self.assertRaisesRegex(RuntimeError, f"No {split} pixels"),
                ):
                    train_adapter.main()
            self.assertEqual(dest.read_bytes(), b"existing")
            self.assertEqual(list(Path(root).iterdir()), [dest])


class CheckpointChecks(unittest.TestCase):
    def test_joint_training_rejects_empty_runs(self):
        for option in ("--epochs", "--max-steps", "--batch-size"):
            with (
                self.subTest(option=option),
                patch("sys.argv", ["train_camoshift.py", option, "0"]),
                self.assertRaisesRegex(ValueError, "positive"),
            ):
                train_camoshift.main()

    def checkpoint(self, use_osdm):
        cfg = {"attack": {"epochs": 2}, "patch": {"size": 4}, "ablation": {"use_osdm": use_osdm}}
        manager = PatchManager(cfg["patch"], None, torch.device("cpu"))
        groups = [{"params": manager.trainable_parameters()}]
        head = None
        loss = manager.patch_rgb.mean()
        if use_osdm:
            head = OffsetGeneratorPerObject(roi_dim=3, hidden_dim=4)
            groups.append({"params": list(head.parameters())})
            loss = loss + head(torch.ones(1, 3)).sum()
        optimizer = torch.optim.Adam(groups)
        loss.backward()
        optimizer.step()
        ckpt = train_camoshift.training_state(manager, optimizer, head)
        ckpt.update(epoch=1, global_step=1, ablation=cfg["ablation"], roi_dim=3)
        return cfg, ckpt

    def test_resume_requires_training_state(self):
        cfg, ckpt = self.checkpoint(True)
        train_camoshift.validate_checkpoint(ckpt, cfg, resume=True)
        for key in (
            "patch_rgba",
            "generator_state_dict",
            "optimizer_state_dict",
            "epoch",
            "global_step",
        ):
            incomplete = ckpt.copy()
            del incomplete[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                train_camoshift.validate_checkpoint(incomplete, cfg, resume=True)
        weights = {k: ckpt[k] for k in ("patch_rgba", "generator_state_dict", "roi_dim")}
        train_camoshift.validate_checkpoint(weights, cfg, resume=False)
        with self.assertRaisesRegex(ValueError, "total epoch"):
            train_camoshift.validate_checkpoint(dict(ckpt, epoch=2), cfg, resume=True)
        ckpt["optimizer_state_dict"]["state"].popitem()
        with self.assertRaisesRegex(ValueError, "Incomplete Adam state"):
            train_camoshift.validate_checkpoint(ckpt, cfg, resume=True)

    def test_patch_only_checkpoint_has_no_offset_head(self):
        cfg, ckpt = self.checkpoint(False)
        self.assertNotIn("generator_state_dict", ckpt)
        train_camoshift.validate_checkpoint(ckpt, cfg, resume=True)
        train_camoshift.validate_checkpoint(ckpt, cfg, resume=False)
        full_cfg, full = self.checkpoint(True)
        ckpt["generator_state_dict"] = full["generator_state_dict"]
        for resume in (False, True):
            with (
                self.subTest(resume=resume),
                self.assertRaisesRegex(ValueError, "generator_state_dict"),
            ):
                train_camoshift.validate_checkpoint(ckpt, full_cfg, resume=resume)


class JointTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())

    def test_train_configuration(self):
        a = self.cfg["attack"]
        self.assertEqual(
            (a["batch_size"], a["epochs"], a["patch_lr"], a["offset_lr"], a["gradient_clip_norm"]),
            (4, 50, 0.01, 0.0002, 1.0),
        )
        self.assertIsNone(a["init_patch"])
        self.assertEqual(self.cfg["experiment"]["seed"], 2025)
        self.assertEqual(self.cfg["patch"]["style_path"], "./assets/styles/style_1.png")
        self.assertEqual(a["save_dir"], "./runs/paper_full")
        self.assertEqual(
            self.cfg["data"]["manifests"],
            {s: f"manifests/{s}.json" for s in ("train", "val", "test")},
        )
        self.assertTrue(self.cfg["eot"]["enabled"])
        self.assertEqual(self.cfg["eot"]["rotation_deg"], 15.0)
        self.assertEqual(self.cfg["eot"]["shear_range"], 0.0)
        self.assertTrue(self.cfg["patch"]["fixed_alpha"])
        self.assertEqual(self.cfg["patch"]["init_alpha"], 1.0)
        self.assertTrue(self.cfg["osdm"]["use_input_norm"])
        self.assertEqual(self.cfg["osdm"]["alpha"], 1.5)
        self.assertFalse(self.cfg["osdm"]["use_inpaint_cache"])
        self.assertEqual(self.cfg["osdm"]["background_input"], "patched")
        loss = self.cfg["loss"]
        self.assertEqual(
            (
                loss["target_class_mode"],
                loss["anchor_reduce"],
                loss["anchor_topk"],
                loss["anchor_iou_thres"],
            ),
            ("gt", "mean", 0, 0.0),
        )
        self.assertEqual((loss["scm_anchor_iou_thres"], loss["scm_anchor_topk"]), (0.3, 10))

    def test_full_preset_and_patch_initialization(self):
        def resolve(*options):
            with patch("sys.argv", ["train_camoshift.py", "--ablation-preset", "full", *options]):
                return apply_cli_overrides(self.cfg, parse_args())

        self.assertEqual(resolve(), self.cfg)
        self.assertEqual(resolve()["attack"]["epochs"], 50)
        self.assertEqual(resolve("--epochs", "1")["attack"]["epochs"], 1)
        self.assertEqual(self.cfg["victim"]["pyramid_strides"], [8, 16, 32])
        self.cfg["attack"]["init_patch"] = "local.pth"
        self.assertEqual(resolve()["attack"]["init_patch"], "local.pth")
        self.assertEqual(resolve("--init-patch", "other.pth")["attack"]["init_patch"], "other.pth")
        for flag in ("--resume", "--init-weights"):
            self.assertIsNone(resolve(flag, "joint.pth")["attack"]["init_patch"])
        with self.assertRaises(ValueError):
            resolve("--resume", "joint.pth", "--init-patch", "other.pth")
        self.assertFalse(resolve("--learnable-alpha")["patch"]["fixed_alpha"])
        self.assertEqual(self.cfg["attack"]["init_patch"], "local.pth")

    def test_geometric_eot_shared(self):
        cfg = dict(self.cfg["eot"], rotation_p=1.0, affine_p=1.0, brightness_p=0.0, blur_p=0.0)
        patch = torch.rand(1, 1, 36, 36, requires_grad=True)
        rgb, ir, mask = SynchronizedEOT(cfg)(patch.expand(-1, 3, -1, -1), patch, patch)
        self.assertTrue(torch.allclose(rgb[:, 0:1], mask, atol=1e-6))
        self.assertTrue(torch.allclose(ir, mask, atol=1e-6))
        self.assertFalse(torch.equal(patch, mask))
        (rgb.sum() + ir.sum() + mask.sum()).backward()
        self.assertTrue(torch.isfinite(patch.grad).all() and patch.grad.abs().sum() > 0)

    def test_alpha_transfer(self):
        p = torch.rand(1, 4, 8, 8)
        for fixed in (True, False):
            cfg = dict(self.cfg["patch"], size=8, fixed_alpha=fixed)
            manager = PatchManager(cfg, None, torch.device("cpu"))
            self.assertTrue(torch.all(manager.patch_alpha == 1))
            manager.load_patch_tensor(p)
            self.assertTrue(torch.equal(p, manager.export_rgba()))
            self.assertEqual(manager.patch_alpha.requires_grad, not fixed)
            self.assertEqual(len(manager.trainable_parameters()), 1 if fixed else 2)

    def test_aligned_association_and_dual_region_overlap(self):
        pred = torch.tensor(
            [
                [[5.0, 5.0, 10.0, 10.0, 0.99, 0.2]] * 10
                + [
                    [5.0, 5.0, 8.0, 8.0, 0.99, 0.6],
                    [5.0, 5.0, 2.0, 2.0, 0.99, 0.7],
                    [25.0, 5.0, 10.0, 10.0, 0.99, 0.8],
                ]
            ],
            requires_grad=True,
        )
        gt = torch.tensor([[[0.0, 0.0, 10.0, 10.0]]])
        mask = torch.tensor([[True]])
        ids = torch.tensor([[1]])
        loss = self.cfg["loss"]
        scm = anchor_options(loss, aligned=True)
        osdm = anchor_options(loss, aligned=False)
        aligned = gather_anchor_conf_for_boxes(pred, gt, mask, class_ids=ids, **scm)
        self.assertAlmostEqual(aligned.item(), 0.2, places=6)
        subset = gather_anchor_conf_for_boxes(pred[:, 10:], gt, mask, class_ids=ids, **scm)
        self.assertAlmostEqual(subset.item(), 0.6, places=6)
        final = gather_anchor_conf_for_boxes(
            pred,
            gt,
            mask,
            class_ids=ids,
            secondary_boxes_xyxy_px=gt + torch.tensor([20.0, 0.0, 20.0, 0.0]),
            **osdm,
        )
        self.assertAlmostEqual(final.item(), (2.0 + 0.6 + 0.7 + 0.8) / 13, places=6)
        (aligned + final).sum().backward()
        self.assertTrue(torch.all(pred.grad[:, :, 4] == 0))
        self.assertTrue(torch.allclose(pred.grad[:, :10, 5], torch.full((1, 10), 0.1 + 1 / 13)))
        self.assertTrue(torch.allclose(pred.grad[:, 10:, 5], torch.full((1, 3), 1 / 13)))
        old = {k: v for k, v in loss.items() if not k.startswith("scm_anchor_")}
        self.assertEqual(anchor_options(old, aligned=True), osdm)

    def test_lama_only_changes_holes(self):
        model = object.__new__(LaMaInpainter)
        inp = torch.rand(2, 3, 10, 10)
        m = torch.zeros_like(inp[:, :1])
        self.assertTrue(torch.equal(model.inpaint_batch(inp, m), inp))
        m[0, :, 2:6, 3:5] = 1
        model.model = lambda data: {"predicted_image": torch.ones_like(inp)}
        actual = model.inpaint_batch(inp, m)
        self.assertTrue(torch.equal(actual, torch.where(m.bool(), torch.ones_like(inp), inp)))

    def test_mask_and_offset(self):
        synth = MultiObjectSynthesis((32, 32), blur_kernel=15, blur_sigma=5.0)
        boxes = torch.tensor([[[0.5, 0.5, 0.125, 0.125]]])
        count = torch.tensor([1])
        hard = synth.create_union_mask(boxes, count)
        reference = KF.gaussian_blur2d(hard, (15, 15), (5.0, 5.0))
        masks, ok = synth.create_obj_masks(boxes, count)
        sub, indices = synth._create_single_image_soft_masks(boxes[0], 1)
        self.assertTrue(torch.allclose(reference, masks[:, 0]))
        self.assertTrue(torch.allclose(reference, sub))
        self.assertLess(float(sub.max()), 1.0)
        actual = compute_bounded_shifts(
            torch.tensor([[[2.0, -1.0]]]), torch.tensor([[16.0]]), ok, alpha=1.5
        )
        self.assertTrue(torch.allclose(actual, 24.0 * torch.tanh(torch.tensor([[[2.0, -1.0]]]))))

    def test_class_mean_no_cutoff_or_duplicate(self):
        z = torch.tensor(
            [
                [[2.0, 2.0, 2.0, 2.0, 0.01, 0.25]] * 12
                + [[5.0, 2.0, 4.0, 2.0, 0.98, 0.50], [9.0, 2.0, 2.0, 2.0, 0.98, 1.0]]
            ],
            requires_grad=True,
        )
        gt = torch.tensor([[[0.0, 0.0, 5.0, 5.0], [20.0, 20.0, 25.0, 25.0]]])
        shifted = gt.clone()
        shifted[0, 0] += torch.tensor([5.0, 0.0, 5.0, 0.0])
        v = torch.tensor([[True, True]])
        y = gather_anchor_conf_for_boxes(
            z, gt, v, class_ids=torch.tensor([[1, 1]]), secondary_boxes_xyxy_px=shifted
        )
        self.assertAlmostEqual(float(y[0, 0]), 4.5 / 14, places=6)
        self.assertEqual(float(y[0, 1]), 0.0)
        y.sum().backward()
        self.assertTrue(torch.allclose(z.grad[:, :, 5], torch.full_like(z.grad[:, :, 5], 1 / 14)))
        self.assertTrue(torch.equal(z.grad[:, :, 4], torch.zeros_like(z.grad[:, :, 4])))

    def test_haradv_detach(self):
        a = torch.tensor(-0.4, requires_grad=True)
        c = torch.tensor(1.1, requires_grad=True)
        z = torch.tensor(0.0)
        total, _ = compute_haradv_loss(
            scm_attack=a,
            osdm_attack=z,
            scm_cost=c,
            osdm_cost=z,
            loss_cfg=self.cfg["loss"],
            use_osdm=True,
            use_haradv=True,
        )
        total.backward()
        self.assertAlmostEqual(a.grad.item(), 1 + math.exp(-1.1 / 20), places=6)
        self.assertAlmostEqual(c.grad.item(), 0.05 * (1 + math.exp(0.4 / 2)), places=6)
