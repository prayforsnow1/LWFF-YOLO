#!/usr/bin/env python


import argparse
import sys
import tempfile
from pathlib import Path

import _common
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model YAML (configs/... or ultralytics/cfg/models/...) or *.pt")
    p.add_argument("--model-scale", default="", choices=["", "n", "s", "m", "l", "x"],
                   help="model scale used with a generic YAML (e.g. yolo11.yaml with --model-scale s for YOLO11s)")
    p.add_argument("--data", default="datasets/sortwaste.yaml", help="dataset YAML (default: datasets/sortwaste.yaml)")
    p.add_argument("--name", default="lwff_yolo", help="run name, i.e. runs/<name>")
    p.add_argument("--project", default="runs", help="output directory (default: runs)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="", help="'' = auto, '0' = first GPU, 'cpu'")
    p.add_argument("--seed", type=int, default=42, help="paper uses several seeds; average the repeats")
    p.add_argument("--lr0", type=float, default=0.002)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=0.001)
    p.add_argument("--momentum", type=float, default=0.937)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--mosaic", type=float, default=0.7)
    p.add_argument("--mixup", type=float, default=0.05)
    p.add_argument("--cutmix", type=float, default=0.05, help="CutMix probability (paper: 0.05)")
    p.add_argument("--erasing", type=float, default=0.15)
    p.add_argument("--scale", type=float, default=0.5, help="random scale augmentation gain")
    p.add_argument("--translate", type=float, default=0.1)
    p.add_argument("--degrees", type=float, default=0.0)
    p.add_argument("--fliplr", type=float, default=0.5)
    p.add_argument("--close-mosaic", type=int, default=15)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--single-cls", action="store_true", help="treat all classes as one (single-class datasets)")
    p.add_argument("--pretrained", action="store_true",
                   help="initialise from COCO weights; requires --model to be a *.pt checkpoint "
                        "(with a YAML the model is always built from scratch)")
    p.add_argument("--resume", action="store_true", help="resume the run in --project/--name")
    p.add_argument("--exist-ok", action="store_true", help="overwrite an existing run directory")
    _common.add_cdc_arg(p)
    _common.add_loss_args(p)
    return p


def materialise_model(path: str, scale: str) -> str:
    """Return a model path; if a scale is requested for a generic YAML, write a scaled copy."""
    if not scale or not path.endswith((".yaml", ".yml")):
        return path
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["scale"] = scale
    tmp = Path(tempfile.gettempdir()) / f"{Path(path).stem}-{scale}.yaml"
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(tmp)


def main() -> int:
    args = build_parser().parse_args()
    model_path = materialise_model(_common.resolve(args.model), args.model_scale)
    _common.apply_cdc_switch(args)
    _common.apply_loss_switches(args, _common.load_yaml_loss(model_path))
    _common.setup_path()

    from ultralytics import YOLO  # imported after setup_path() -> patched source tree

    model = YOLO(model_path)

    model.train(
        data=_common.resolve(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=7.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=True,
        deterministic=True,
        patience=args.patience,
        pretrained=args.pretrained,
        close_mosaic=args.close_mosaic,
        dropout=args.dropout,
        mosaic=args.mosaic,
        mixup=args.mixup,
        cutmix=args.cutmix,
        erasing=args.erasing,
        scale=args.scale,
        translate=args.translate,
        degrees=args.degrees,
        fliplr=args.fliplr,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        auto_augment=None,
        single_cls=args.single_cls,
        resume=args.resume,
        # loss weights of the paper (§3.1)
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # evaluation protocol of the paper (§3.3)
        conf=0.001,
        iou=0.45,
        max_det=100,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
