# Weights

The repository ships **32 `best.pt` files** (not all 60):

| configuration | checkpoints kept |
|---|---|
| **YOLO11n (baseline)** | all three seeds |
| **LWFF-YOLO** | all three seeds |
| **VisDrone / Wheat, baseline and LWFF** | all three seeds each |
| the other 14 configurations (+CDC, +EMA, ..., SDS, EPAN, P2, WIoU, ...) | the **seed-42** run only |

Path: `results/logs/<run>/weights/best.pt`.
No `last.pt` is shipped (it would double the size).
## 1. Best values per configuration (the `best.pt` epoch)

| config | seed | lr0 | mAP@50 | mAP@50:95 | run directory |
|---|---|---|---|---|---|
| YOLO11n | 42/43/44 | 0.002 | 38.96 | 28.63 | `logs/YOLOv11_baseline*` |
| +CDC | 42/43/44 | 0.002 | 39.61 | 29.58 | `logs/yolo11_cdc*` |
| +EMA | 42/43/44 | 0.002 | 40.23 | 30.33 | `logs/yolo11_ema*` |
| +GatedFusion | 42/43/44 | 0.002 | 41.61 | 30.99 | `logs/yolo11_gatedfusion*` |
| +DySample | 42/43/44 | 0.002 | 44.26 | 32.90 | `logs/yolo11+dysample_*` |
| +NWD+ShapeIoU | 42/43/44 | 0.002 | 43.64 | 31.47 | `logs/yolo11_NWD+Shape*` |
| +PConv | 42/43/44 | 0.002 | 40.60 | 30.01 | `logs/yolo11_pconv*` |
| **LWFF-YOLO** | 42/43/44 | 0.002 | **47.32** | **35.21** | `logs/lwff_yolo*` |
| YOLOv8n | 42/43/44 | 0.002 | 38.83 | 28.71 | `logs/YOLOv8_baseline*` |
| YOLOv10n | 42/43/44 | 0.002 | 37.93 | 28.07 | `logs/YOLOv10_baseline*` |
| YOLO11s | 42/43/44 | 0.002 | 45.82 | 35.30 | `logs/YOLOv11s_baseline*` |
| YOLO11n-SDS | 42/43/44 | 0.002 | 43.87 | 32.93 | `logs/sds_yolo*` |
| YOLO11n-EPAN | 42/43/44 | 0.002 | 45.79 | 34.36 | `logs/yolo11_epan*` |
| YOLO11n-P2 | 42/43/44 | 0.002 | 38.74 | 28.57 | `logs/yolo11_p2*` |
| YOLO11n-WIoU | 42/43/44 | 0.002 | 40.29 | 30.00 | `logs/yolo11_wiou*` |
| YOLO26n | 42/43/44 | 0.002 | 37.57 | 27.25 | `logs/yolo26*` |
| VisDrone baseline | 42/43/44 | 0.002 | 31.96 | 17.48 | `logs/yolov11_VisDrone*` |
| VisDrone-LWFF | 42/43/44 | 0.002 | 36.39 | 19.80 | `logs/lwff_VisDrone*` |
| Wheat baseline | 42/43/44 | 0.002 | 93.26 | 53.88 | `logs/yolo11n_wheat_yolo_baseline*` |
| Wheat-LWFF | 42/43/44 | 0.002 | 96.56 | 56.90 | `logs/lwff_yolo_wheat_opt*` |

Per-run P / R / mAP / best epoch: [`../results/runs.csv`](../results/runs.csv) and
[`../results/README.md`](../results/README.md).

## 2. Checking a checkpoint without any dataset

`best.pt` stores the validation metrics of the epoch it was saved at, so the numbers of the
tables can be checked with `torch.load` alone:

```python
import torch
c = torch.load("results/logs/lwff_yolo/weights/best.pt", map_location="cpu", weights_only=False)
print(c["train_metrics"])          # mAP50 / mAP50-95 / precision / recall
print(c["train_args"]["lr0"], c["train_args"]["seed"])
```

Some checkpoints pickle module class names (`C3k2_PConv_Ghost`, `Fusion`,
`ultralytics.nn.modules.space_to_depth`); when reading them with plain `torch.load`, register
those aliases first (see `ultralytics/nn/modules/baseline_ops.py`) or load them through
`scripts/val.py`, which handles this automatically.

## 3. Publishing the weights

Checkpoints are available from the corresponding authors on request.