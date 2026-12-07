# scripts/legacy — the training scripts of the individual experiments

Only the **training scripts** are kept; the consolidated versions live one level up.

## 1. Directories

| directory | experiment | scripts |
|---|---|---|
| `background/` | background-subset helpers used by `docs/EXPERIMENTS.md` Section 6 | `evaluate_complex_background.py`, `split_subsets.py` |
| `ECF-YOLO/` | SDS / EPAN comparison baselines | `mytrain_epan.py`, `mytrain_sds_ours.py` |
| `lwff/` | the main project: baseline and Wheat | `mytrain_baseline.py`, `mytrain_baseline_wheat.py` |
| `YOLO11-P2/` | extra P2 detection head | `mytrain_p2.py` |
| `yolo11_base/` | official baselines (v8n / v10n / 11n / 11s) | `mytrain_baseline.py` |
| `yolo11_cdc/` | CDC ablation | `mytrain_baseline.py` |
| `yolo11_dysample/` | DySample ablation | `mytrain_baseline.py` |
| `yolo11_ema/` | EMA ablation (CDC + EMA) | `mytrain_baseline.py` |
| `yolo11_GatedFusion/` | GatedFusion ablation | `mytrain_baseline.py` |
| `yolo11_NWD+Shape/` | NWD + Shape-IoU ablation | `mytrain_baseline.py` |
| `yolo11_pconv/` | PConv ablation | `mytrain_baseline.py` |
| `yolo11_Wlou/` | WIoU ablation | `mytrain_baseline.py` |
| `yolo26_base/` | YOLO26n | `mytrain_baseline.py` |

## 2. Original script → consolidated entry point

| original script | how to run it now |
|---|---|
| `lwff/mytrain_baseline.py` | `python scripts/train.py --model ultralytics/cfg/models/11/yolo11.yaml` |
| `lwff/mytrain_baseline_wheat.py` | `--data datasets/wheat.yaml --single-cls` |
| `ECF-YOLO/mytrain_sds_ours.py` | `--model configs/compare/yolo11n-sds.yaml` |
| `ECF-YOLO/mytrain_epan.py` | `--model configs/compare/yolo11n-epan.yaml` |
| `YOLO11-P2/mytrain_p2.py` | `--model configs/compare/yolo11n-p2.yaml` |
| `yolo11_*/mytrain_baseline.py` | stock YAML + the edit of that module in `configs/README.md` |

