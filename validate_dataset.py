#!/usr/bin/env python3
"""Automated YOLO dataset integrity and quality validation script.

Checks file pairing, image integrity, EXIF orientation, YOLO coordinate bounds,
tiny/duplicate bounding boxes, train/val image leakage, and metadata sync,
then prints a structured summary report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXIF_ORIENTATION_TAG = 274
CORNER_TOL = 1e-4


@dataclass
class Issue:
    severity: str  # "ERROR" or "WARNING"
    code: str
    split: str
    file: str
    message: str
    line: int | None = None


@dataclass
class SplitStats:
    split: str
    total_images: int = 0
    positive_images: int = 0
    negative_images: int = 0
    total_boxes: int = 0


@dataclass
class ValidationReport:
    dataset_dir: str
    status: str
    classes: dict[int, str]
    splits: dict[str, SplitStats]
    total_images: int
    total_positive_images: int
    total_negative_images: int
    total_boxes: int
    box_area_pct_summary: dict[str, float]
    box_px_min_side_summary: dict[str, float]
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)


def load_yaml_config(yaml_path: Path, issues: list[Issue]) -> tuple[dict[int, str], dict[str, str]]:
    """Parse dataset.yaml into (class_map, split_paths)."""
    default_splits = {"train": "images/train", "val": "images/val"}
    if not yaml_path.exists():
        issues.append(Issue("ERROR", "MISSING_CONFIG", "root", yaml_path.name, "dataset.yaml not found."))
        return {}, default_splits

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    raw_names = cfg.get("names", {})
    classes = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {i: str(v) for i, v in enumerate(raw_names)}
    )
    if "nc" in cfg and classes and int(cfg["nc"]) != len(classes):
        issues.append(Issue("ERROR", "CLASS_COUNT_MISMATCH", "root", yaml_path.name, f"nc={cfg['nc']} != len(names)={len(classes)}."))

    splits = {s: cfg.get(s, f"images/{s}") for s in ("train", "val")}
    return classes, splits


def compute_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over Union between two (x1, y1, x2, y2) normalized boxes."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if inter <= 0.0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def load_metadata(dataset_dir: Path) -> dict[tuple[str, str], bool]:
    """Read optional metadata.csv to cross-check expected positive/negative status."""
    meta_path = dataset_dir / "metadata.csv"
    if not meta_path.exists():
        return {}
    expected: dict[tuple[str, str], bool] = {}
    with meta_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pos = (row.get("is_positive") or "").strip().lower()
            if pos in {"true", "false"}:
                expected[(row["split"].strip(), row["filename"].strip())] = pos == "true"
    return expected


def check_image(img_path: Path, split: str, issues: list[Issue]) -> tuple[int, int] | None:
    """Verify image readability, dimensions, and EXIF orientation tag."""
    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            im.load()
            w, h = im.size
            orientation = (im.getexif() or {}).get(EXIF_ORIENTATION_TAG, 1)
            if orientation != 1:
                issues.append(Issue("WARNING", "EXIF_ORIENTATION", split, img_path.name, f"Non-identity EXIF orientation ({orientation})."))
            if w <= 0 or h <= 0:
                issues.append(Issue("ERROR", "INVALID_DIMENSIONS", split, img_path.name, f"Invalid dimensions {w}x{h}."))
                return None
            return w, h
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        issues.append(Issue("ERROR", "CORRUPT_IMAGE", split, img_path.name, f"Corrupt/unreadable image: {exc}"))
        return None


def parse_and_check_labels(
    lbl_path: Path,
    split: str,
    img_w: int,
    img_h: int,
    classes: dict[int, str],
    issues: list[Issue],
    tiny_area: float,
    tiny_px: float,
    max_aspect: float,
    dup_iou: float,
) -> list[tuple[int, int, float, float, float, float, float, float]]:
    """Parse YOLO .txt label file and validate coordinates + box quality.

    Returns list of (line_num, class_id, xc, yc, bw, bh, px_w, px_h).
    """
    boxes = []
    for line_num, raw in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            issues.append(Issue("ERROR", "INVALID_FORMAT", split, lbl_path.name, f"Expected 5 columns, got {len(parts)}.", line_num))
            continue

        try:
            cid_f = float(parts[0])
            if not cid_f.is_integer():
                raise ValueError
            cid = int(cid_f)
            xc, yc, bw, bh = (float(x) for x in parts[1:])
        except ValueError:
            issues.append(Issue("ERROR", "NON_NUMERIC_COORD", split, lbl_path.name, f"Invalid numeric values: {stripped!r}", line_num))
            continue

        if classes and cid not in classes:
            issues.append(Issue("ERROR", "UNKNOWN_CLASS_ID", split, lbl_path.name, f"class_id {cid} not in {sorted(classes)}.", line_num))
        if not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
            issues.append(Issue("ERROR", "NON_FINITE_COORD", split, lbl_path.name, "NaN/Inf coordinate.", line_num))
            continue

        bad = False
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            issues.append(Issue("ERROR", "CENTER_OUT_OF_BOUNDS", split, lbl_path.name, f"Center ({xc:.4f}, {yc:.4f}) outside [0, 1].", line_num))
            bad = True
        if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            issues.append(Issue("ERROR", "INVALID_BOX_SIZE", split, lbl_path.name, f"Size ({bw:.4f}, {bh:.4f}) must be in (0, 1].", line_num))
            bad = True
        if not bad:
            x1, y1, x2, y2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
            if x1 < -CORNER_TOL or y1 < -CORNER_TOL or x2 > 1.0 + CORNER_TOL or y2 > 1.0 + CORNER_TOL:
                issues.append(Issue("ERROR", "CORNER_OUT_OF_BOUNDS", split, lbl_path.name, f"Box corners ({x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f}) exceed [0, 1].", line_num))
                bad = True
        if bad:
            continue

        px_w, px_h = bw * img_w, bh * img_h
        area = bw * bh
        if area < tiny_area or min(px_w, px_h) < tiny_px:
            issues.append(Issue("WARNING", "TINY_BOX", split, lbl_path.name, f"Tiny box ({px_w:.1f}x{px_h:.1f} px, {area*100:.3f}% area).", line_num))
        if area > 0.95:
            issues.append(Issue("WARNING", "OVERSIZED_BOX", split, lbl_path.name, f"Near-full-frame box ({area*100:.1f}% area).", line_num))
        aspect = max(px_w / px_h, px_h / px_w)
        if aspect > max_aspect:
            issues.append(Issue("WARNING", "EXTREME_ASPECT_RATIO", split, lbl_path.name, f"Extreme aspect ratio ({aspect:.1f}:1, {px_w:.1f}x{px_h:.1f} px).", line_num))

        boxes.append((line_num, cid, xc, yc, bw, bh, px_w, px_h))

    # Duplicate / near-duplicate box detection within the same image
    for i in range(len(boxes)):
        ln1, c1, xc1, yc1, w1, h1, _, _ = boxes[i]
        b1 = (xc1 - w1 / 2, yc1 - h1 / 2, xc1 + w1 / 2, yc1 + h1 / 2)
        for j in range(i + 1, len(boxes)):
            ln2, c2, xc2, yc2, w2, h2, _, _ = boxes[j]
            if c1 != c2:
                continue
            b2 = (xc2 - w2 / 2, yc2 - h2 / 2, xc2 + w2 / 2, yc2 + h2 / 2)
            if all(abs(u - v) < 1e-6 for u, v in zip((xc1, yc1, w1, h1), (xc2, yc2, w2, h2))):
                issues.append(Issue("WARNING", "DUPLICATE_BOX", split, lbl_path.name, f"Exact duplicate of line {ln1}.", ln2))
            elif compute_iou(b1, b2) >= dup_iou:
                issues.append(Issue("WARNING", "NEAR_DUPLICATE_BOX", split, lbl_path.name, f"High overlap with line {ln1} (IoU={compute_iou(b1, b2):.3f}).", ln2))

    return boxes


def validate_dataset(
    dataset_dir: Path,
    *,
    tiny_area_threshold: float = 0.0005,
    tiny_px_threshold: float = 16.0,
    max_aspect_ratio: float = 10.0,
    duplicate_iou_threshold: float = 0.90,
) -> ValidationReport:
    """Run all automated checks across train/val splits and return a structured report."""
    dataset_dir = dataset_dir.resolve()
    issues: list[Issue] = []
    classes, splits_cfg = load_yaml_config(dataset_dir / "dataset.yaml", issues)
    metadata = load_metadata(dataset_dir)

    split_stats: dict[str, SplitStats] = {}
    hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    areas_pct: list[float] = []
    min_sides: list[float] = []

    for split, rel_img in splits_cfg.items():
        stats = SplitStats(split=split)
        split_stats[split] = stats
        img_dir = dataset_dir / rel_img
        lbl_dir = dataset_dir / (rel_img.replace("images/", "labels/", 1) if rel_img.startswith("images/") else f"labels/{split}")

        if not img_dir.is_dir() or not lbl_dir.is_dir():
            issues.append(Issue("ERROR", "MISSING_DIR", split, rel_img, f"Missing image or label directory for '{split}'."))
            continue

        images = {p.stem: p for p in sorted(img_dir.iterdir()) if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS}
        labels = {p.stem: p for p in sorted(lbl_dir.iterdir()) if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".txt"}
        stats.total_images = len(images)

        for orphan in sorted(set(labels) - set(images)):
            issues.append(Issue("ERROR", "ORPHAN_LABEL", split, labels[orphan].name, "Label has no matching image."))

        for stem, img_path in images.items():
            hashes[hashlib.sha256(img_path.read_bytes()).hexdigest()].append((split, img_path.name))
            dims = check_image(img_path, split, issues)
            if dims is None:
                continue

            lbl_path = labels.get(stem)
            if lbl_path is None:
                issues.append(Issue("ERROR", "MISSING_LABEL", split, img_path.name, f"Missing label file '{stem}.txt'."))
                continue

            boxes = parse_and_check_labels(
                lbl_path, split, dims[0], dims[1], classes, issues,
                tiny_area_threshold, tiny_px_threshold, max_aspect_ratio, duplicate_iou_threshold,
            )
            is_pos = len(boxes) > 0
            stats.positive_images += int(is_pos)
            stats.negative_images += int(not is_pos)
            stats.total_boxes += len(boxes)

            for _, _, _, _, bw, bh, px_w, px_h in boxes:
                areas_pct.append(bw * bh * 100.0)
                min_sides.append(min(px_w, px_h))

            if (split, img_path.name) in metadata and metadata[(split, img_path.name)] != is_pos:
                issues.append(Issue("WARNING", "METADATA_MISMATCH", split, img_path.name, f"metadata.csv expects is_positive={metadata[(split, img_path.name)]}, found {len(boxes)} box(es)."))

        if stats.total_images and stats.negative_images == 0:
            issues.append(Issue("WARNING", "NO_NEGATIVES_IN_SPLIT", split, rel_img, f"Split '{split}' has 0 negative control images."))

    # Detect duplicate images within a split (warning) or across train/val (hard error)
    for digest, hits in hashes.items():
        if len(hits) < 2:
            continue
        names = ", ".join(f"{sp}/{fn}" for sp, fn in hits)
        if len({sp for sp, _ in hits}) > 1:
            issues.append(Issue("ERROR", "TRAIN_VAL_LEAKAGE", "cross-split", names, f"Identical image across splits ({digest[:12]})."))
        else:
            issues.append(Issue("WARNING", "DUPLICATE_IMAGE", hits[0][0], names, f"Duplicate image within split ({digest[:12]})."))

    errors = [i for i in issues if i.severity == "ERROR"]
    warnings = [i for i in issues if i.severity == "WARNING"]
    status = "FAIL" if errors else ("PASS_WITH_WARNINGS" if warnings else "PASS")

    def summarize(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0}
        return {"min": round(min(vals), 3), "median": round(statistics.median(vals), 3), "mean": round(statistics.mean(vals), 3), "max": round(max(vals), 3)}

    return ValidationReport(
        dataset_dir=str(dataset_dir),
        status=status,
        classes=classes,
        splits=split_stats,
        total_images=sum(s.total_images for s in split_stats.values()),
        total_positive_images=sum(s.positive_images for s in split_stats.values()),
        total_negative_images=sum(s.negative_images for s in split_stats.values()),
        total_boxes=sum(s.total_boxes for s in split_stats.values()),
        box_area_pct_summary=summarize(areas_pct),
        box_px_min_side_summary=summarize(min_sides),
        errors=errors,
        warnings=warnings,
    )


def print_report(report: ValidationReport) -> None:
    """Print a concise summary table plus itemized errors and warnings."""
    bar = "=" * 72
    print(f"{bar}\nYOLO DATASET VALIDATION REPORT\n{bar}")
    print(f"Dataset : {report.dataset_dir}")
    print(f"Status  : {report.status}  (Errors: {len(report.errors)} | Warnings: {len(report.warnings)})")
    print(f"Classes : {', '.join(f'{k}: {v}' for k, v in sorted(report.classes.items()))}")
    print("-" * 72)
    print(f"{'Split':<10} {'Images':>8} {'Share':>8} {'Positive':>10} {'Negative':>10} {'Boxes':>8} {'Boxes/Pos':>10}")
    print("-" * 72)
    for sp, s in report.splits.items():
        share = (s.total_images / report.total_images * 100) if report.total_images else 0.0
        avg = (s.total_boxes / s.positive_images) if s.positive_images else 0.0
        print(f"{sp:<10} {s.total_images:>8d} {share:>7.1f}% {s.positive_images:>10d} {s.negative_images:>10d} {s.total_boxes:>8d} {avg:>10.2f}")
    print("-" * 72)
    avg_tot = (report.total_boxes / report.total_positive_images) if report.total_positive_images else 0.0
    neg_pct = (report.total_negative_images / report.total_images * 100) if report.total_images else 0.0
    print(f"{'TOTAL':<10} {report.total_images:>8d} {'100.0%':>8} {report.total_positive_images:>10d} {report.total_negative_images:>10d} {report.total_boxes:>8d} {avg_tot:>10.2f}")
    print(f"Negative Control Rate : {neg_pct:.1f}% ({report.total_negative_images}/{report.total_images} images)")
    if report.total_boxes:
        a, p = report.box_area_pct_summary, report.box_px_min_side_summary
        print(f"Box Area (% of image) : min={a['min']:.3f}%  median={a['median']:.3f}%  mean={a['mean']:.3f}%  max={a['max']:.3f}%")
        print(f"Box Min Side (pixels) : min={p['min']:.1f}px  median={p['median']:.1f}px  mean={p['mean']:.1f}px  max={p['max']:.1f}px")

    for title, items in (("HARD ERRORS", report.errors), ("QUALITY WARNINGS", report.warnings)):
        if items:
            print(f"\n{'-' * 72}\n{title} ({len(items)}):")
            for it in items:
                loc = f":{it.line}" if it.line else ""
                print(f"  [{it.severity}:{it.code}] ({it.split}) {it.file}{loc} — {it.message}")
    print(bar)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a YOLO object detection dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"), help="Dataset root directory.")
    parser.add_argument("--tiny-area-threshold", type=float, default=0.0005, help="Min normalized box area (default: 0.0005).")
    parser.add_argument("--tiny-px-threshold", type=float, default=16.0, help="Min box side in pixels (default: 16.0).")
    parser.add_argument("--duplicate-iou-threshold", type=float, default=0.90, help="Near-duplicate IoU threshold (default: 0.90).")
    parser.add_argument("--max-aspect-ratio", type=float, default=10.0, help="Max box aspect ratio (default: 10.0).")
    args = parser.parse_args(argv)

    report = validate_dataset(
        args.dataset_dir,
        tiny_area_threshold=args.tiny_area_threshold,
        tiny_px_threshold=args.tiny_px_threshold,
        max_aspect_ratio=args.max_aspect_ratio,
        duplicate_iou_threshold=args.duplicate_iou_threshold,
    )
    print_report(report)
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
