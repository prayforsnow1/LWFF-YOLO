# configs — model configurations

Two families live here:

| directory | file | what it is |
|---|---|---|
| `lwff/` | `yolo11n-lwff.yaml` | **the model of the paper**: two CDC layers in the stem, EMA after SPPF, four GatedFusion nodes instead of `Concat`, two DySample upsamplers, eight `C3k2_PConv` blocks |
| `compare/` | `yolo11n-sds.yaml` | comparison baseline: SDS-YOLO (space-to-depth + CARAFE upsampling + four-scale head) |
| | `yolo11n-epan.yaml` | comparison baseline: EPAN / BiFPN fusion nodes (ECF-YOLO neck) |
| | `yolo11n-p2.yaml` | comparison baseline: extra P2 detection head, `Detect(P2-P5)` |

The remaining rows of the comparison table use the stock Ultralytics configs and therefore
have no file here:

| row | config |
|---|---|
| YOLOv8n | `ultralytics/cfg/models/v8/yolov8.yaml` |
| YOLOv10n | `ultralytics/cfg/models/v10/yolov10n.yaml` |
| YOLO11n | `ultralytics/cfg/models/11/yolo11.yaml` |
| YOLO11s | `ultralytics/cfg/models/11/yolo11.yaml` with `--model-scale s` |
| YOLO26n | `yolo26n.yaml` of the official Ultralytics release that ships YOLO26 |
| +WIoU | loss only, no model file |

## 1. Training a configuration

```bash
# the full model
python scripts/train.py --model configs/lwff/yolo11n-lwff.yaml --seed 42 --name lwff_yolo

# a comparison baseline
python scripts/train.py --model configs/compare/yolo11n-sds.yaml  --seed 42 --name cmp_sds
python scripts/train.py --model configs/compare/yolo11n-epan.yaml --seed 42 --name cmp_epan
python scripts/train.py --model configs/compare/yolo11n-p2.yaml   --seed 42 --name cmp_p2
```

Hyper-parameters (epochs, batch, lr, augmentation) are **not** in the YAML files; they are
the defaults of `scripts/train.py`.

## 2. Reproducing an ablation row of Table 2

The ablation rows are built by editing the stock `ultralytics/cfg/models/11/yolo11.yaml`;
no separate files are shipped. Every row also needs the loss switches below, either in a
`loss:` block at the top of the YAML or on the command line.

| row | edit the backbone / head | loss switches |
|---|---|---|
| +CDC | replace the first two `Conv` lines with `CDC` | nwd 0 / s 0 |
| +EMA | insert one `EMA` line between `SPPF` and `C2PSA` | nwd 0 / s 0 |
| +GatedFusion | replace the four `Concat` lines with `GatedFusion` | nwd 0 / s 0 |
| +DySample | replace the two `nn.Upsample` lines with `DySample` | nwd 0 / s 0 |
| +NWD+ShapeIoU | no structural change | nwd 1.0 / s 1.5 |
| +PConv | replace the eight `C3k2` lines with `C3k2_PConv` | nwd 0 / s 0 |

### +CDC

```yaml
  - [-1, 1, CDC, [64, 3, 2]]     # 0-P1/2   (was Conv)
  - [-1, 1, CDC, [128, 3, 2]]    # 1-P2/4   (was Conv)
```

### +EMA

```yaml
  - [-1, 1, SPPF, [1024, 5]]     # 9
  - [-1, 1, EMA, [1024]]         # 10  <-- new line
  - [-1, 2, C2PSA, [1024]]       # 11
```

### +GatedFusion

```yaml
  - [[-1, 6], 1, GatedFusion, [1]]    # cat backbone P4
  - [[-1, 4], 1, GatedFusion, [1]]    # cat backbone P3
  - [[-1, 13], 1, GatedFusion, [1]]   # cat head P4
  - [[-1, 10], 1, GatedFusion, [1]]   # cat head P5
```

### +DySample

```yaml
  - [-1, 1, DySample, [2]]       # P5 -> P4  (was nn.Upsample)
  - [-1, 1, DySample, [2]]       # P4 -> P3  (was nn.Upsample)
```

### +NWD+ShapeIoU

No structure change; only the loss:

```yaml
loss:
  nwd_weight: 1.0
  shape_iou_scale: 1.5
```

### +PConv

```yaml
  - [-1, 2, C3k2_PConv, [256, 0.25]]     # 2
  - [-1, 2, C3k2_PConv, [512, 0.25]]     # 4
  - [-1, 2, C3k2_PConv, [512, 0.5]]      # 6
  - [-1, 2, C3k2_PConv, [1024, 0.5]]     # 8
  - [-1, 2, C3k2_PConv, [512, 0.5]]      # 13
  - [-1, 2, C3k2_PConv, [256, 0.5]]      # 16  (P3/8-small)
  - [-1, 2, C3k2_PConv, [512, 0.5]]      # 19  (P4/16-medium)
  - [-1, 2, C3k2_PConv, [1024, 0.5]]     # 22  (P5/32-large)
```

## 3. Loss switches

NWD and Shape-IoU act inside the loss and are controlled either by the `loss:` block of the
YAML or from the command line (command line wins):

```bash
--nwd-weight 1.0 --shape-iou-scale 1.5   # full model / +NWD+ShapeIoU rows
--nwd-weight 0   --shape-iou-scale 0     # every other row: NWD off, regression falls back to CIoU
```

Precedence: **command line > `loss:` block of the YAML > off (0 / 0)**. Only the YAMLs that
declare a `loss:` block enable the two terms, so the official baselines train with plain CIoU.

## 4. Conventions

- one YAML per model, lower case, ASCII only: `yolo11n-<variant>.yaml`;
- training hyper-parameters live in `scripts/train.py`, not in the YAML;
- official baselines are not copied, point `--model` at `ultralytics/cfg/models/...`;
- checkpoint naming: `<model>-<dataset>.pt` (for example `lwff-yolo-sortwaste.pt`).
