# configs/compare/deim — DEIM-D-FINE-M (CVPR 2025)

The configuration used for the DEIM row of Table 4. Copy these seven files into a
`DEIM/configs/` tree that already contains the upstream repository and run:

```bash
ulimit -n 65535
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py -c configs/deim_dfine/deim_m_lr1e-3.yml --use-amp --seed 42 --output-dir ./outputs/deim_m_s42
```

| file | role |
|---|---|
| `deim_dfine/deim_m_lr1e-3.yml` | **the configuration of the reported row** |
| `deim_dfine/deim_m_lr5e-4.yml` | learning-rate ablation (lr 5e-4) |
| `deim_dfine/deim_m_lr1e-3_cm50.yml` | close-mosaic ablation (closes at epoch 50 instead of 80) |
| `deim_dfine/deim_hgnetv2_m_sortwaste.yml` | DEIM-M wrapper (pretrained off, 100 epochs) |
| `deim.yml` / `dfine_hgnetv2.yml` | solver / model defaults (upstream `configs/base/`) |
| `dataset/sortwaste_detection.yml` | dataset definition (8 classes, batch 20) |

Key settings: HGNetv2-B2 backbone, 4-layer DFINE decoder, Dense O2O + MAL,
`pretrained: False`, AdamW lr 1e-3 (backbone 1e-4), batch 20, 100 epochs,
flat-cosine schedule (`flat_epoch 49`), mosaic 0.5 + mixup 0.5 (epochs 4-49),
close-mosaic at epoch 80, AMP with a non-finite-loss guard.

## Data

`sortwaste_detection.yml` reads the split in COCO format:

| what | where |
|---|---|
| annotations | [`datasets/sortwaste/annotations/`](../../../datasets/sortwaste/annotations/) — `instances_train.json` (3,705) and `instances_val.json` (780), shipped in this repository |
| images | `img_folder` in `sortwaste_detection.yml`, currently `/path/to/SortWaste/…` — point it at your local copy of the YOLO layout described in [`datasets/sortwaste.yaml`](../../../datasets/sortwaste.yaml) |


## Layout

The files keep the upstream directory layout of the DEIM repository, so the
`__include__` entries resolve without edits once they are copied back:

```
DEIM/configs/
├── base/            dfine_hgnetv2.yml, deim.yml          ← copy from configs/compare/deim/
├── dataset/         sortwaste_detection.yml              ← copy from configs/compare/deim/dataset/
└── deim_dfine/      deim_m_lr1e-3.yml, deim_m_lr5e-4.yml,
                     deim_m_lr1e-3_cm50.yml,
                     deim_hgnetv2_m_sortwaste.yml         ← copy from configs/compare/deim/deim_dfine/
```

`deim_hgnetv2_m_coco.yml` — the DEIM-M skeleton that every `deim_dfine/*.yml` includes — is
**part of the upstream repository** and is therefore not duplicated here.

Run folder: [`results/logs/DEIM-D-FINE-M_s42/`](../../../results/logs/DEIM-D-FINE-M_s42/)
(weights + per-epoch log + metrics).
