# Paper tables → reproduction commands

All commands are run from the repository root. Conventions: `PY=python`,
`DATA=datasets/sortwaste.yaml`, `CFG_LWFF=configs/lwff/yolo11n-lwff.yaml`.

You do **not** need `pip install ultralytics`: the patched package ships inside this
repository (`ultralytics/`), and every script in `scripts/` prepends the repository root
to `sys.path` before importing it.

## 1. Unified training recipe (Section 3.1)

The defaults of `scripts/train.py` are exactly the recipe of the paper, shared by every
row; only `--model`, `--seed` and the loss switches change.

| setting | value | setting | value |
|---|---|---|---|
| epochs | 200 | optimizer | AdamW |
| image size | 640 | lr0 / lrf | 0.002 / 0.01 |
| batch | 24 | momentum / weight decay | 0.937 / 0.001 |
| cosine LR | yes | warmup | 7 epochs |
| dropout | 0.1 | mosaic / mixup / cutmix | 0.7 / 0.05 / 0.05 |
| random erasing | 0.15 | hsv_h / hsv_s / hsv_v | 0.015 / 0.7 / 0.4 |
| scale / translate / fliplr | 0.5 / 0.1 / 0.5 | close_mosaic | 15 |
| pretrained | no (from scratch) | patience | 30 |
| loss weights box/cls/dfl | 7.5 / 0.5 / 1.5 | eval conf / NMS IoU | 0.001 / 0.45 |

Every configuration is trained with **three random seeds**; the tables report the mean.
The full list of 63 runs is in [`results/runs.csv`](../results/runs.csv).

> `pretrained=False` is a no-op in this Ultralytics version: what decides whether a run
> starts from COCO weights is the model argument. `YOLO("yolo11n.pt")` loads COCO weights,
> `YOLO("yolo11n.yaml")` starts from scratch.

## 2. Which epoch is reported

- Tables 2, 4, 7: the **`best.pt` epoch** (the epoch with the highest
  fitness = `0.1·mAP50 + 0.9·mAP50:95`);
- P / R / mAP@50 / mAP@50:95 are printed by `scripts/val.py`;
- the full list of runs is in [`../results/runs.csv`](../results/runs.csv).

## 3. Table 2 — module ablation (`results/table1_ablation.csv`)

```bash
# baseline (stock YAML; the loss switches are off by default)
python scripts/train.py --model ultralytics/cfg/models/11/yolo11.yaml --seed 42 --name base_11n

# full model
python scripts/train.py --model configs/lwff/yolo11n-lwff.yaml --seed 42 --name lwff_yolo

# sixth row (+NWD+ShapeIoU): the architecture is the baseline, only the loss changes
python scripts/train.py --model ultralytics/cfg/models/11/yolo11.yaml \
    --nwd-weight 1.0 --shape-iou-scale 1.5 --seed 42 --name abl_nwd_shapeiou
```

The other five rows (+CDC, +EMA, +GatedFusion, +DySample, +PConv) are produced by editing
`ultralytics/cfg/models/11/yolo11.yaml`; the exact lines to change are listed in
[`../configs/README.md`](../configs/README.md) Section 2. Save each edit under a new name,
for example:

```bash
cp ultralytics/cfg/models/11/yolo11.yaml runs/yolo11n-cdc.yaml   # then apply the +CDC edit
python scripts/train.py --model runs/yolo11n-cdc.yaml \
    --nwd-weight 0 --shape-iou-scale 0 --seed 42 --name abl_cdc
```

Run each configuration with `--seed 42`, `--seed 43` and `--seed 44`.

## 4. Table 3 — parameters / GFLOPs

```bash
python scripts/complexity.py --models configs/lwff/yolo11n-lwff.yaml \
    configs/compare/*.yaml ultralytics/cfg/models/11/yolo11.yaml \
    ultralytics/cfg/models/v8/yolov8.yaml ultralytics/cfg/models/v10/yolov10n.yaml
```

## 5. Table 4 — comparison with other detectors (`results/table3_comparison.csv`)

```bash
# official baselines
python scripts/train.py --model ultralytics/cfg/models/v8/yolov8.yaml    --seed 42 --name base_v8n
python scripts/train.py --model ultralytics/cfg/models/v10/yolov10n.yaml --seed 42 --name base_v10n
python scripts/train.py --model ultralytics/cfg/models/11/yolo11.yaml   --seed 42 --name base_11n
python scripts/train.py --model ultralytics/cfg/models/11/yolo11.yaml --model-scale s --seed 42 --name base_11s

# three re-implemented improved baselines
python scripts/train.py --model configs/compare/yolo11n-sds.yaml  --seed 42 --name cmp_sds
python scripts/train.py --model configs/compare/yolo11n-epan.yaml --seed 42 --name cmp_epan
python scripts/train.py --model configs/compare/yolo11n-p2.yaml   --seed 42 --name cmp_p2
```

### 5.1 DEIM-D-FINE-M

One transformer detector is included in the comparison. It is trained **from scratch**,
on the same split, at the same input resolution (640×640) and with the same three-seed
protocol (42 / 43 / 44) as every other row.

| model | venue | params | GFLOPs | FPS | P | R | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|---|---|---|
| DEIM-D-FINE-M | CVPR 2025 | 19.48 M | 57.71 | 27.7 | 39.89 | 44.61 | 41.68 | **32.17** |

| model | backbone / decoder | recipe |
|---|---|---|
| DEIM-D-FINE-M | HGNetv2-B2 + 4-layer DFINE decoder, Dense O2O + MAL | AdamW, lr 1e-3 (backbone 1e-4), batch 20, 100 epochs, mosaic/mixup with close-mosaic at epoch 80 |

```bash
# DEIM (official repo)
cd DEIM
ulimit -n 65535
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py -c configs/deim_dfine/deim_m_lr1e-3.yml --use-amp --seed 42 --output-dir ./outputs/deim_m_s42
```

## 6. Table 5 — four background subsets (`results/table4_background.csv`)

The test split (776 images) is split into four mutually exclusive subsets by simple image
statistics:

| subset | criterion | images | baseline P/R/mAP50/m95 | LWFF P/R/mAP50/m95 | ΔmAP50 | Δm95 |
|---|---|---|---|---|---|---|
| Low-interference | everything else | 351 | 41.1 / 40.9 / 39.6 / 28.8 | 46.8 / 48.1 / 45.5 / 33.8 | +5.9 | +5.0 |
| Texture interference | Laplacian variance ≥ 82 | 95 | 37.7 / 44.2 / 40.8 / 28.5 | 49.4 / 49.7 / 49.0 / 34.9 | +8.2 | +6.4 |
| Reflection / low contrast | highlight pixels ≥ 3.8% | 100 | 36.2 / 41.9 / 38.2 / 27.5 | 47.8 / 49.0 / 46.0 / 34.6 | +7.8 | +7.1 |
| High-density clutter | objects per image ≥ 19 | 230 | 38.9 / 39.1 / 37.7 / 25.6 | 45.3 / 47.3 / 45.2 / **34.8** | +7.5 | **+9.2** |

```bash
# 1) build the subsets (writes datasets/subsets/)
python scripts/legacy/background/split_subsets.py
#    input : datasets/sortwaste/test/{images,labels}
#    output: datasets/subsets/<subset>/{images,labels} plus one YAML per subset
#    thresholds: --n-obj / --lap-var / --highlight (defaults 19 / 82 / 0.038)

# 2) evaluate each subset (defaults to the three seeds shipped in this repository)
python scripts/legacy/background/evaluate_complex_background.py
#    -> results/complex_background_results.csv (one row per model run × subset)
```

Both scripts prepend the repository root to `sys.path`, so they **use the vendored
ultralytics 8.3.163**. The `path: subsets/<name>` entry of each subset YAML is resolved
against ultralytics' `datasets_dir` (default in this repository: `<repo>/datasets`).

The evaluation protocol matches the rest of the paper (`conf=0.001`, `iou=0.45`,
`max_det=100`, `imgsz=640`); each subset is evaluated with the three seeds and averaged.
The splitting rules are documented in `datasets/subsets/README.md`.

## 7. Table 7 — cross-dataset + CDGR (`results/table6_cross_dataset.csv`)

```bash
# SortWaste reuses Tables 2/4; VisDrone2019 and Global Wheat are trained and tested independently
python scripts/train.py --data datasets/visdrone2019.yaml --model configs/lwff/yolo11n-lwff.yaml \
    --seed 42 --name lwff_visdrone
python scripts/train.py --data datasets/wheat.yaml --model configs/lwff/yolo11n-lwff.yaml \
    --seed 42 --single-cls --name lwff_wheat

# CDGR (geometric mean of the three per-dataset ratios)
python scripts/cdgr.py --base 38.96 31.96 93.26 --ours 47.32 36.39 96.56
```

## 8. Evaluation and figures

```bash
python scripts/val.py --weights results/logs/lwff_yolo/weights/best.pt --split test
python scripts/predict.py --weights results/logs/lwff_yolo/weights/best.pt \
    --source datasets/sortwaste/images/val
```