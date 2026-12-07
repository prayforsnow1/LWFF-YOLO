# datasets/subsets — the four background subsets (Table 5)

The subsets are carved out of the SortWaste **test split (776 images)** by simple image
statistics; they support the background-robustness experiment of Section 3.7.
The splitting script is `scripts/legacy/background/split_subsets.py`.

## 1. Rules (mutually exclusive, applied in this order)

| subset | YAML | criterion | images |
|---|---|---|---|
| High-density clutter | `high_density.yaml` | number of annotated objects **>= 19** (~p75) | 230 |
| Texture interference | `texture.yaml` | Laplacian variance **>= 82** (~p70) | 95 |
| Reflection / low contrast | `reflection_lowcontrast.yaml` | highlight pixels (grey > 220) **>= 3.8%** (~p70) | 100 |
| Low-interference | `low_interference.yaml` | none of the three above | 351 |
| **total** | | | **776** |

Priority: clutter -> texture -> reflection -> low-interference. Every image belongs to exactly
one subset, so the four counts add up to the size of the test split.

## 2. Structure of a YAML

Each file describes a **single split** (`train` and `val` both point to `images`) because the
subsets are only used for inference:

```yaml
path: subsets/high_density
train: images
val: images
nc: 8
names: {0: pet, 1: pead, ...}
```

`path` is relative to the repository root; an absolute path also works. The subset images are
not committed (size), generate them with the script.

## 3. How to reproduce

```bash
# 1) build the subsets (needs the SortWaste test images and labels)
python scripts/legacy/background/split_subsets.py

# 2) evaluate each subset (edit MODEL_PATHS at the top of the script, or pass --models)
python scripts/legacy/background/evaluate_complex_background.py
#    -> results/complex_background_results.csv
```

The aggregated numbers are in [`results/table4_background.csv`](../../results/table4_background.csv).

## 4. Notes

- The three thresholds (19 / 82 / 3.8%) are **quantiles of this test split** (p75 / p70 / p70);
  recalibrate them for another dataset.
- The evaluation protocol matches the rest of the paper: `conf=0.001`, `iou=0.45`,
  `max_det=100`, `imgsz=640`.
- Each subset is evaluated with the three seeds and averaged before filling Table 5.
