import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from PIL import Image

import train_adapter
from camoshift.data import (
    SCHEMA,
    PairedRGBIRDataset,
    build_manifest,
    collate_paired_batch,
    write_manifest,
)
from camoshift.data.cdupatch import PixelBatches, check_gradients, gradient_pairs, split_pixels
from camoshift.models.adapter import RGB2IRAdapter


class TestData(unittest.TestCase):
    def test_manifest_round_trip(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            rgb, ir, labels = [root / k for k in ("visible", "infrared", "labels")]
            for directory in (rgb, ir, labels):
                directory.mkdir()
            for name in ("sample", "missing", "empty"):
                Image.new("RGB", (16, 12), (255, 0, 0)).save(rgb / (name + ".png"))
                if name != "missing":
                    Image.new("L", (16, 12), 0).save(ir / (name + ".png"))
            (labels / "sample.txt").write_text("4 0.5 0.5 0.8 0.2\n0 0.1 0.1 0 0\n")
            (labels / "empty.txt").write_text("")
            data = build_manifest(rgb_dir=rgb, ir_dir=ir, label_dir=labels, split="test", workers=1)
            self.assertEqual(data["summary"]["valid_pairs"], 2)
            self.assertEqual(data["summary"]["invalid_objects"], 1)
            self.assertEqual(data["summary"]["excluded_pairs"], 1)
            manifest = root / "index.json"
            write_manifest(manifest, data)
            ds = PairedRGBIRDataset(
                split="test", manifest_path=manifest, img_size=16, verify_labels=True
            )
            thermal, visible, boxes, cls, n, names = collate_paired_batch([ds[0], ds[1]])
            self.assertEqual(names[1], "test__sample")
            self.assertEqual(n.tolist(), [0, 1])
            self.assertEqual(cls.tolist(), [[-1], [4]])
            self.assertEqual(boxes.shape, (2, 1, 4))
            self.assertEqual(float(thermal.sum()), 0.0)
            self.assertTrue(torch.all(visible[:, 0] == 1))
            (labels / "sample.txt").write_text("")
            with self.assertRaises(RuntimeError):
                ds[1]

    def test_invalid_manifest_entries(self):
        with TemporaryDirectory() as td:
            manifest = Path(td) / "test.json"
            entry = dict(name="test__a", class_ids=[5], boxes_norm_cxcywh=[[0.5] * 4])
            for entries, reason in [
                ([], "Empty manifest"),
                ([entry], "Unexpected class"),
                ([dict(entry, class_ids=[])], "Mismatched"),
            ]:
                with self.subTest(reason=reason):
                    write_manifest(
                        manifest, dict(schema=SCHEMA, split="test", entries=entries), overwrite=True
                    )
                    with self.assertRaisesRegex(ValueError, reason):
                        PairedRGBIRDataset(split="test", manifest_path=manifest)


class CDUPatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for folder in ("vis", "infra"):
            (self.root / folder).mkdir()
        for n, rgb, intensity in ((1, (255, 0, 0), 40), (10, (0, 255, 0), 210)):
            ext = "jpg" if n == 10 else "png"
            Image.new("RGB", (4, 3), rgb).save(self.root / f"vis/{n}.{ext}")
            Image.new("L", (5, 2), intensity).save(self.root / f"infra/{n}.png")

    def test_stems_split_and_alignment(self):
        self.assertEqual(len(gradient_pairs(self.root)), 2)
        self.assertIn("2 CDUPatch", check_gradients(self.root))
        train, val = split_pixels(self.root, size=5)
        self.assertEqual((len(train), len(val)), (40, 10))
        self.assertTrue(torch.equal(val, split_pixels(self.root, size=5)[1]))
        for pixels in (train, val):
            loader = PixelBatches(pixels, 7, shuffle=True)
            self.assertEqual(len(loader), (len(pixels) + 6) // 7)
            for ir, rgb in loader:
                self.assertEqual(rgb.shape[1:], (3, 1, 1))
                self.assertEqual(ir.shape[1:], (1, 1, 1))
                self.assertTrue(torch.equal(ir[:, 0] > 0.5, rgb[:, 1] > 0.5))

    def test_incomplete_or_ambiguous_pair(self):
        extra = self.root / "infra/1.jpg"
        extra.write_bytes((self.root / "infra/1.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            gradient_pairs(self.root)
        extra.unlink()
        (self.root / "infra/1.png").unlink()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            gradient_pairs(self.root)

    def test_local_training_and_strict_load(self):
        cfg = yaml.safe_load((Path(train_adapter.PROJECT_ROOT) / "config.yaml").read_text())
        cfg["experiment"]["device"] = "cpu"
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))
        dest = self.root / "weights/adapter.pth"
        args = [
            "train_adapter.py",
            "--config",
            str(config),
            "--cdupatch-dir",
            str(self.root),
            "--epochs",
            "1",
            "--save-path",
            str(dest),
            "--batch-size",
            "8",
        ]
        with (
            patch("sys.argv", args),
            patch.object(
                train_adapter, "split_pixels", return_value=split_pixels(self.root, size=5)
            ),
        ):
            train_adapter.main()
        model = RGB2IRAdapter(hidden_dim=cfg["adapter"]["hidden_dim"])
        model.load_state_dict(torch.load(dest, map_location="cpu", weights_only=True), strict=True)
        self.assertEqual(model(torch.ones(1, 3, 4, 4)).shape, (1, 1, 4, 4))
        log = json.loads((dest.parent / "adapter_history.json").read_text())
        self.assertEqual(log["source"], "CDUPatch")
        self.assertEqual(log["learning_rate"], 1e-4)
        self.assertEqual(len(log["history"]), 1)
