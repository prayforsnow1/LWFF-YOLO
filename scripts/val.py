#!/usr/bin/env python
"""Validate a checkpoint on the SortWaste / VisDrone / Wheat splits.

Prints P, R, mAP@50, mAP@50:95, and can append
the result to a CSV file. The evaluation protocol of the paper (§3.3) is
conf=0.001 and NMS IoU=0.45, which are the defaults below.

Examples
--------
python scripts/val.py --weights runs/lwff_yolo/weights/best.pt
python scripts/val.py --weights runs/lwff_yolo/weights/best.pt --data datasets/wheat.yaml --single-cls
python scripts/val.py --weights runs/lwff_yolo/weights/best.pt --split test --csv results/val_lwff.csv
"""

import argparse
import csv
from pathlib import Path

import _common


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="checkpoint (.pt) or model YAML")
    p.add_argument("--data", default="datasets/sortwaste.yaml")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="")
    p.add_argument("--conf", type=float, default=0.001, help="confidence threshold (paper: 0.001)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (paper: 0.45)")
    p.add_argument("--max-det", type=int, default=100)
    p.add_argument("--single-cls", action="store_true")
    p.add_argument("--csv", default="", help="append the overall metrics to this CSV file")
    _common.add_cdc_arg(p)
    _common.add_loss_args(p)
    return p


def main() -> int:
    args = build_parser().parse_args()
    _common.apply_cdc_switch(args)
    _common.apply_loss_switches(args)
    _common.setup_path()
    _common.enable_legacy_compat()

    from ultralytics import YOLO

    model = YOLO(_common.resolve(args.weights))
    metrics = model.val(
        data=_common.resolve(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        single_cls=args.single_cls,
        plots=False,
        verbose=True,
    )

    row = _common.report(Path(args.weights).stem, metrics)
    row["split"] = args.split
    print("\n== overall ==")
    for k, v in row.items():
        print(f"  {k:10s} {v}")

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        with out.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
