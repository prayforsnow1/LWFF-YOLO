#!/usr/bin/env python
"""Run inference and save annotated images (qualitative figures, Fig. 8 / Fig. 11).

Examples
--------
python scripts/predict.py --weights runs/lwff_yolo/weights/best.pt --source path/to/belt_scene.jpg
python scripts/predict.py --weights runs/lwff_yolo/weights/best.pt --source path/to/folder --name lwff_demo
"""

import argparse
from pathlib import Path

import _common


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="image, directory, or glob")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", default="")
    p.add_argument("--name", default="predict")
    p.add_argument("--project", default="runs/predict")
    _common.add_cdc_arg(p)
    args = p.parse_args()

    _common.apply_cdc_switch(args)
    _common.setup_path()
    _common.enable_legacy_compat()
    from ultralytics import YOLO

    model = YOLO(_common.resolve(args.weights))
    results = model.predict(
        source=_common.resolve(args.source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
    )
    print(f"{len(results)} image(s) annotated -> {Path(args.project) / args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
