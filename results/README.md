# Results — computed from the 63 runs shipped in this repository

The tables below are the `best.pt` values of the runs under `results/logs/`
(one folder per training run, plus the `best.pt` of 33 of them).

The reported epoch is the **`best.pt` epoch** (the epoch with the highest Ultralytics
fitness = `0.1 × mAP@50 + 0.9 × mAP@50:95`).

## 1. Files

| file | paper table | contents |
|---|---|---|
| `table1_ablation.csv` | Table 2 | 8 ablation rows: P / R / mAP@50 / mAP@50:95 + params / GFLOPs + seeds / lr0 |
| `table2_complexity.csv` | Table 3 | parameters / GFLOPs (`scripts/complexity.py`, 640×640, nc=8) |
| `table3_comparison.csv` | Table 4 | comparison against 10 detectors (v8n / v10n / 11n / 11s / SDS / EPAN / P2 / WIoU / YOLO26n / DEIM-D-FINE-M) |
| `table4_background.csv` | Table 5 | four background subsets, baseline vs LWFF, both deltas |
| `table6_cross_dataset.csv` | Table 7 | SortWaste / VisDrone2019 / Global Wheat, per-dataset CDGR and the geometric mean |
| `runs.csv` | — | provenance of all 63 runs: config / seed / lr0 / best epoch / P / R / mAP |
| `logs/<run>/` | — | 19 standard artifacts per run: `args.yaml`, `results.csv`, `results.jpg`, four PR/F1/P/R curves, two confusion matrices, `labels.jpg`, `train_batch0-2`, `val_batch0-2` labels/pred, and `weights/best.pt` (or `best.pth` for DEIM) for 33 runs |

> Images inside `logs/<run>/` are down-scaled JPEG (charts 800 px q82, batch images
> 400 px q68) to keep the image artifacts small. Runs without
> `weights/` ship their `results.csv`, `args.yaml` and curves.

> The three `logs/DEIM-D-FINE-M_s*/` runs ship `args.yaml`, `best.json`, `results.csv` and
> `log.txt` — no curve or confusion-matrix images; only `s42` additionally ships
> `weights/best.pth`.

## 2. Current numbers

### Table 2 — module ablation

| config | P | R | mAP@50 | mAP@50:95 | n | seed |
|---|---|---|---|---|---|---|
| YOLO11n | 38.79 | 45.51 | 38.96 | 28.63 | 160.99 | 3 | 42/43/44 |
| +CDC | 42.09 | 43.76 | 39.61 | 29.58 | 3 | 42/43/44 |
| +EMA | 42.07 | 44.77 | 40.23 | 30.33 | 3 | 42/43/44 |
| +GatedFusion | 41.74 | 46.16 | 41.61 | 30.99 | 3 | 42/43/44 |
| +DySample | 41.76 | 49.41 | 44.26 | 32.90 | 3 | 42/43/44 |
| +NWD+ShapeIoU | 39.76 | 49.15 | 43.64 | 31.47 | 3 | 42/43/44 |
| +PConv | 41.92 | 44.73 | 40.60 | 30.01 | 3 | 42/43/44 |
| **LWFF-YOLO** | **48.38** | **49.22** | **47.32** | **35.21** | 3 | 42/43/44 |

### Table 4 — comparison

| model | P | R | mAP@50 | mAP@50:95 | FPS |
|---|---|---|---|---|---|
| YOLOv8n | 38.65 | 44.73 | 38.83 | 28.71 | 195.87 |
| YOLOv10n | 39.77 | 41.08 | 37.93 | 28.07 | 177.70 |
| YOLO11n | 38.79 | 45.51 | 38.96 | 28.63 | 160.99 |
| YOLO11s | 49.53 | 46.18 | 45.82 | 35.30 | 157.69 |
| YOLO11n-SDS | 44.34 | 46.83 | 43.87 | 32.93 | 130.67 |
| YOLO11n-EPAN | 46.49 | 47.87 | 45.79 | 34.36 | 164.64 |
| YOLO11n-P2 | 40.89 | 44.14 | 38.74 | 28.57 | 139.06 |
| YOLO11n-WIoU | 42.04 | 43.86 | 40.29 | 30.00 | 160.99 |
| YOLO26n | 39.35 | 43.69 | 37.57 | 27.25 | 169.17 |
| DEIM-D-FINE-M | 39.89 | 44.61 | 41.68 | 32.17 | 27.70 |

### Table 7 — cross-dataset

| dataset | baseline mAP@50 / m95 | LWFF mAP@50 / m95 | CDGR@50 | CDGR@95 |
|---|---|---|---|---|
| SortWaste | 38.96 / 28.63 | **47.32 / 35.21** | 1.2146 | 1.2298 |
| VisDrone2019 | 31.96 / 17.48 | 36.39 / 19.80 | 1.1386 | 1.1327 |
| Global Wheat | 93.26 / 53.88 | 96.56 / 56.90 | 1.0354 | 1.0561 |
| **geometric mean** | | | **1.1271** | **1.1373** |

## 3. `runs.csv` — provenance of the 63 runs

`runs.csv` holds one row per training run — the `seed` column identifies which of
the three seeds it is — while the tables above report the three-seed mean.

| column | meaning |
|---|---|
| `config` | configuration name (or a cross-dataset group such as `VisDrone-baseline` / `Wheat-LWFF`) |
| `seed` / `lr0` | copied from that run's `args.yaml` |
| `best_epoch` | the epoch with the highest fitness |
| `P` / `R` / `mAP50` / `mAP50-95` | validation metrics at that epoch |