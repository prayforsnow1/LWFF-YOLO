#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Table 7 re-run: VisDrone2019 + Global Wheat, unified recipe (from scratch)
#
# Same configuration as the main experiments (Tables 2 and 4):
#   pretrained = false (the model is built from the YAML, no COCO weights)
#   lr0 = 0.002, lrf = 0.01, 200 epochs, batch 24, imgsz 640, AdamW, cosine LR
#   mosaic 0.7 / mixup 0.05 / cutmix 0.05 / dropout 0.1
#   box 7.5 / cls 0.5 / dfl 1.5, conf 0.001, NMS IoU 0.45, max_det 100
# The only per-dataset difference: Wheat is single-class, hence --single-cls.
#
# 4 configurations x 3 seeds = 12 trainings
#   baseline : ultralytics/cfg/models/11/yolo11.yaml
#   ours     : configs/lwff/yolo11n-lwff.yaml
#
# Usage:
#   bash scripts/reproduce_cross.sh              # all 12 runs (seeds 42/43/44)
#   bash scripts/reproduce_cross.sh 42           # seed 42 only
#   bash scripts/reproduce_cross.sh 42 visdrone  # VisDrone, seed 42 only
# ---------------------------------------------------------------------------
set -euo pipefail

SEEDS=${1:-"42 43 44"}
WHICH=${2:-"both"}          # both | visdrone | wheat

BASE=ultralytics/cfg/models/11/yolo11.yaml
OURS=configs/lwff/yolo11n-lwff.yaml
D_VIS=datasets/visdrone2019.yaml
D_WHEAT=datasets/wheat.yaml

run_vis() {
  local S=$1
  echo "=== VisDrone  baseline  seed=$S ==="
  python scripts/train.py --model "$BASE" --data "$D_VIS" \
      --lr0 0.002 --seed "$S" --name "visdrone_base_s${S}" --exist-ok
  echo "=== VisDrone  LWFF-YOLO seed=$S ==="
  python scripts/train.py --model "$OURS" --data "$D_VIS" \
      --lr0 0.002 --seed "$S" --name "visdrone_lwff_s${S}" --exist-ok
}

run_wheat() {
  local S=$1
  echo "=== Wheat     baseline  seed=$S ==="
  python scripts/train.py --model "$BASE" --data "$D_WHEAT" --single-cls \
      --lr0 0.002 --seed "$S" --name "wheat_base_s${S}" --exist-ok
  echo "=== Wheat     LWFF-YOLO seed=$S ==="
  python scripts/train.py --model "$OURS" --data "$D_WHEAT" --single-cls \
      --lr0 0.002 --seed "$S" --name "wheat_lwff_s${S}" --exist-ok
}

for S in $SEEDS; do
  case "$WHICH" in
    both)     run_vis "$S"; run_wheat "$S" ;;
    visdrone) run_vis "$S" ;;
    wheat)    run_wheat "$S" ;;
    *) echo "unknown argument $WHICH (expected both|visdrone|wheat)"; exit 1 ;;
  esac
done

echo
echo "Done. Evaluate with:"
echo "  python scripts/val.py --weights runs/<name>/weights/best.pt --data $D_VIS --split val"
echo "then update results/table6_cross_dataset.csv and the CDGR values (scripts/cdgr.py)."
