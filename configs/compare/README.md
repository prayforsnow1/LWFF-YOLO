# configs/compare — the comparison baselines of Table 4

Three YOLO baselines need a modified network and therefore have a YAML here; the rest are
stock Ultralytics models or loss-only changes. The DEIM transformer used for the last row of
Table 4 lives in its own sub-directory, [`deim/`](deim/).

## 1. What is here

| file | what it changes | params | GFLOPs |
|---|---|---|---|
| `yolo11n-sds.yaml` | SSD-style `space_to_depth` stem layers + `CARAFE` upsampling + one extra scale | 2.98 M | 14.9 |
| `yolo11n-epan.yaml` | four `Fusion` nodes (EPAN / BiFPN) with an extra `Conv` on each branch | 1.25 M | 14.5 |
| `yolo11n-p2.yaml` | an extra `nn.Upsample` + `Concat` + `C3k2` stage and `Detect(P2-P5)` | 2.67 M | 10.4 |

All three set `loss: {nwd_weight: 0, shape_iou_scale: 0}`, i.e. plain CIoU regression, so
the comparison isolates the architecture.

## 2. The other six rows

| row | configuration | note |
|---|---|---|
| YOLOv8n | `ultralytics/cfg/models/v8/yolov8.yaml` | official |
| YOLOv10n | `ultralytics/cfg/models/v10/yolov10n.yaml` | official |
| YOLO11n | `ultralytics/cfg/models/11/yolo11.yaml` | official, also the baseline of Table 2 |
| YOLO11s | `ultralytics/cfg/models/11/yolo11.yaml` + `--model-scale s` | official |
| YOLO11n-WIoU | `ultralytics/cfg/models/11/yolo11.yaml` | only the regression loss changes |
| YOLO26n | `yolo26n.yaml` (Ultralytics release with YOLO26 support) | official |
| DEIM-D-FINE-M | [`deim/deim_m_lr1e-3.yml`](deim/) | official repo, Dense O2O + MAL, from scratch |

## 3. Results (Table 4 of the paper, `results/table3_comparison.csv`)

| model | params | GFLOPs | P | R | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|---|
| YOLOv8n | 3.01 M | 8.2 | 38.65 | 44.73 | 38.83 | 28.71 |
| YOLOv10n | 2.71 M | 8.4 | 39.77 | 41.08 | 37.93 | 28.07 |
| YOLO11n | 2.59 M | 6.4 | 38.79 | 45.51 | 38.96 | 28.63 |
| YOLO11s | 9.43 M | 21.6 | 49.53 | 46.18 | 45.82 | 35.3 |
| YOLO11n-SDS | 2.98 M | 14.9 | 44.34 | 46.83 | 43.87 | 32.93 |
| YOLO11n-EPAN | 1.25 M | 14.5 | 46.49 | 47.87 | 45.79 | 34.36 |
| YOLO11n-P2 | 2.67 M | 10.4 | 40.89 | 44.14 | 38.74 | 28.57 |
| YOLO11n-WIoU | 2.59 M | 6.4 | 42.04 | 43.86 | 40.29 | 30.0 |
| YOLO26n | 2.51 M | 5.9 | 39.35 | 43.69 | 37.57 | 27.25 |
| DEIM-D-FINE-M | 19.48 M | 57.71 | 39.89 | 44.61 | 41.68 | 32.17 |

## 4. How to run

```bash
python scripts/train.py --model configs/compare/yolo11n-sds.yaml  --seed 42 --name cmp_sds
python scripts/train.py --model configs/compare/yolo11n-epan.yaml --seed 42 --name cmp_epan
python scripts/train.py --model configs/compare/yolo11n-p2.yaml   --seed 42 --name cmp_p2

# stock baselines
python scripts/train.py --model ultralytics/cfg/models/v8/yolov8.yaml    --seed 42 --name base_v8n
python scripts/train.py --model ultralytics/cfg/models/v10/yolov10n.yaml --seed 42 --name base_v10n
python scripts/train.py --model ultralytics/cfg/models/11/yolo11.yaml   --seed 42 --name base_11n
python scripts/train.py --model ultralytics/cfg/models/11/yolo11.yaml   --model-scale s --seed 42 --name base_11s
```