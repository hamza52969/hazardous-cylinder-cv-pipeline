# Hazardous Item Dataset Curation & Quality Pipeline

Computer Vision object detection dataset (`0: pressurized_cylinder`), labeling guidelines, and automated YOLO validation pipeline for detecting pressurized gas cylinders and fire extinguishers in mixed waste and cluttered industrial environments.

## Dataset Summary

| Split | Images | Share | Positive | Hard Negative | Bounding Boxes | Avg Boxes / Positive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | 22 | 75.9% | 16 | 6 | 46 | 2.88 |
| **`val`** | 7 | 24.1% | 5 | 2 | 9 | 1.80 |
| **Total** | **29** | **100.0%** | **21** | **8 (27.6%)** | **55** | **2.62** |

- **Sources & Licensing:** 100% open/reusable images (16 Wikimedia Commons, 9 Unsplash, 4 Openverse/Flickr CC) with full URL, license, author attribution, and edge-case tags logged in [`dataset/metadata.csv`](dataset/metadata.csv).
- **Image Hygiene:** EXIF orientation baked into pixels (`ImageOps.exif_transpose`), normalized RGB JPEGs (max 1280 px), zero SHA-256 duplicates.
- **Hard Negatives:** Verified `0`-byte `.txt` controls including a real waste-to-energy incinerator bunker, PVC pipes with T-joints, 55-gallon oil drums, construction debris, crushed bulky scrap metal, clay pots, and stacked paint buckets.

## Repository Structure

```text
hazardous-cylinder-cv-pipeline/
├── dataset/
│   ├── dataset.yaml               # YOLO dataset configuration (nc: 1)
│   ├── metadata.csv               # Source provenance, licensing, split & tags
│   ├── images/
│   │   ├── train/                 # 22 JPEGs (cyl_001..016, neg_001..006)
│   │   └── val/                   #  7 JPEGs (cyl_017..021, neg_007..008)
│   └── labels/
│       ├── train/                 # 22 YOLO .txt files (46 boxes, 6 empty)
│       └── val/                   #  7 YOLO .txt files ( 9 boxes, 2 empty)
├── docs/
│   └── LABELING_GUIDELINE.md      # 1-page annotation rules & edge-case criteria
├── tests/
│   └── test_validate_dataset.py   # 8 synthetic fault-injection unit tests
├── validate_dataset.py            # Standalone CLI dataset integrity & QA audit
├── requirements.txt               # Pillow, PyYAML
└── README.md
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Audit the dataset
python3 validate_dataset.py --dataset-dir dataset

# Run synthetic fault-injection unit tests for the validator
python3 -m unittest discover -s tests -v
```

### Sample Validation Output

```text
========================================================================
YOLO DATASET VALIDATION REPORT
========================================================================
Status  : PASS_WITH_WARNINGS  (Errors: 0 | Warnings: 2)
Classes : 0: pressurized_cylinder
------------------------------------------------------------------------
Split        Images    Share   Positive   Negative    Boxes  Boxes/Pos
------------------------------------------------------------------------
train            22    75.9%         16          6       46       2.88
val               7    24.1%          5          2        9       1.80
------------------------------------------------------------------------
TOTAL            29   100.0%         21          8       55       2.62
Negative Control Rate : 27.6% (8/29 images)
Box Area (% of image) : min=0.091%  median=3.783%  mean=8.506%  max=60.826%
Box Min Side (pixels) : min=15.8px  median=114.6px mean=143.6px max=734.0px
```

## Key Documents

- **Labeling Guideline:** [`docs/LABELING_GUIDELINE.md`](docs/LABELING_GUIDELINE.md)
- **Dataset Metadata & Provenance:** [`dataset/metadata.csv`](dataset/metadata.csv)
