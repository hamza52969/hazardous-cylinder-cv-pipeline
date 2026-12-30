"""Synthetic fault-injection unit tests for validate_dataset.py.

Verifies that every critical error check and quality warning triggers reliably
on intentionally broken synthetic datasets while clean datasets pass with 0 issues.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from validate_dataset import validate_dataset


def _make_clean_dataset(root: Path) -> None:
    """Create a minimal valid 4-image YOLO dataset (2 train, 2 val, 1 neg each)."""
    for sp in ("train", "val"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    (root / "dataset.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: pressurized_cylinder\n",
        encoding="utf-8",
    )

    specs = [
        ("train", "pos_1.jpg", (220, 40, 40), "0 0.5000 0.5000 0.3000 0.4000\n"),
        ("train", "neg_1.jpg", (40, 120, 200), ""),
        ("val", "pos_2.jpg", (40, 180, 90), "0 0.4000 0.6000 0.2500 0.3500\n"),
        ("val", "neg_2.jpg", (180, 160, 40), ""),
    ]
    for sp, fname, color, lbl in specs:
        img = Image.new("RGB", (640, 480), color)
        img.save(root / "images" / sp / fname, format="JPEG", quality=92)
        (root / "labels" / sp / f"{Path(fname).stem}.txt").write_text(lbl, encoding="utf-8")


class TestValidateDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="yolo_val_test_"))
        _make_clean_dataset(self.tmp)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_clean_dataset_passes(self) -> None:
        report = validate_dataset(self.tmp)
        self.assertEqual(report.status, "PASS")
        self.assertEqual(len(report.errors), 0)
        self.assertEqual(len(report.warnings), 0)
        self.assertEqual(report.total_images, 4)
        self.assertEqual(report.total_positive_images, 2)
        self.assertEqual(report.total_negative_images, 2)
        self.assertEqual(report.total_boxes, 2)

    def test_missing_and_orphan_labels_fail(self) -> None:
        (self.tmp / "labels" / "train" / "pos_1.txt").unlink()
        (self.tmp / "labels" / "val" / "ghost.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        report = validate_dataset(self.tmp)
        codes = {e.code for e in report.errors}
        self.assertEqual(report.status, "FAIL")
        self.assertIn("MISSING_LABEL", codes)
        self.assertIn("ORPHAN_LABEL", codes)

    def test_corrupt_image_fails(self) -> None:
        (self.tmp / "images" / "train" / "pos_1.jpg").write_bytes(b"not a real jpeg file")
        report = validate_dataset(self.tmp)
        self.assertIn("CORRUPT_IMAGE", {e.code for e in report.errors})

    def test_invalid_coordinates_and_class_fail(self) -> None:
        bad_lines = "\n".join(
            [
                "0 1.20 0.50 0.20 0.20",  # center > 1.0
                "0 0.50 0.50 0.00 0.20",  # zero width
                "0 0.95 0.50 0.20 0.20",  # corner > 1.0 (0.95 + 0.10 = 1.05)
                "3 0.50 0.50 0.20 0.20",  # unknown class_id
            ]
        )
        (self.tmp / "labels" / "train" / "pos_1.txt").write_text(bad_lines + "\n", encoding="utf-8")
        report = validate_dataset(self.tmp)
        codes = {e.code for e in report.errors}
        self.assertIn("CENTER_OUT_OF_BOUNDS", codes)
        self.assertIn("INVALID_BOX_SIZE", codes)
        self.assertIn("CORNER_OUT_OF_BOUNDS", codes)
        self.assertIn("UNKNOWN_CLASS_ID", codes)

    def test_tiny_and_duplicate_boxes_warn(self) -> None:
        lines = "\n".join(
            [
                "0 0.5000 0.5000 0.3000 0.4000",
                "0 0.5000 0.5000 0.3000 0.4000",  # exact duplicate
                "0 0.5020 0.5010 0.2990 0.3990",  # near-duplicate (high IoU)
                "0 0.1000 0.1000 0.0100 0.0100",  # tiny box (6.4 x 4.8 px)
            ]
        )
        (self.tmp / "labels" / "train" / "pos_1.txt").write_text(lines + "\n", encoding="utf-8")
        report = validate_dataset(self.tmp)
        warn_codes = {w.code for w in report.warnings}
        self.assertEqual(report.status, "PASS_WITH_WARNINGS")
        self.assertIn("DUPLICATE_BOX", warn_codes)
        self.assertIn("NEAR_DUPLICATE_BOX", warn_codes)
        self.assertIn("TINY_BOX", warn_codes)

    def test_train_val_leakage_fails(self) -> None:
        shutil.copyfile(
            self.tmp / "images" / "train" / "pos_1.jpg",
            self.tmp / "images" / "val" / "pos_2.jpg",
        )
        report = validate_dataset(self.tmp)
        self.assertEqual(report.status, "FAIL")
        self.assertIn("TRAIN_VAL_LEAKAGE", {e.code for e in report.errors})

    def test_exif_orientation_warns(self) -> None:
        img_path = self.tmp / "images" / "train" / "pos_1.jpg"
        with Image.open(img_path) as im:
            exif = im.getexif()
            exif[274] = 6  # Rotate 90 CW EXIF flag
            im.save(img_path, format="JPEG", exif=exif)
        report = validate_dataset(self.tmp)
        self.assertIn("EXIF_ORIENTATION", {w.code for w in report.warnings})

    def test_metadata_mismatch_warns(self) -> None:
        (self.tmp / "metadata.csv").write_text(
            "filename,split,is_positive\n"
            "pos_1.jpg,train,false\n"
            "neg_1.jpg,train,false\n"
            "pos_2.jpg,val,true\n"
            "neg_2.jpg,val,false\n",
            encoding="utf-8",
        )
        report = validate_dataset(self.tmp)
        self.assertIn("METADATA_MISMATCH", {w.code for w in report.warnings})


if __name__ == "__main__":
    unittest.main()
