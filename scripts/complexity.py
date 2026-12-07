#!/usr/bin/env python
"""Report parameters and GFLOPs of one or several model YAMLs (Table 3).

Uses the same measurement path as the paper (``thop``, 640x640, doubled MACs),
i.e. ``ultralytics.utils.torch_utils.get_flops``; no checkpoint and no dataset
are required.

Examples
--------
python scripts/complexity.py --models configs/lwff/yolo11n-lwff.yaml \
    configs/compare/yolo11n-p2.yaml ultralytics/cfg/models/11/yolo11n.yaml
python scripts/complexity.py --models configs/lwff/yolo11n-lwff.yaml \
    configs/compare/yolo11n-sds.yaml configs/compare/yolo11n-epan.yaml \
    configs/compare/yolo11n-p2.yaml --csv results/table2_complexity.csv
"""

import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

import _common


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="one or more model YAMLs")
    p.add_argument("--scale", default="n", help="model scale letter used for the YAML (default: n)")
    p.add_argument("--nc", type=int, default=8, help="number of classes used for the measurement (default: 8)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--csv", default="")
    return p


def measure(yaml_path: str, scale: str, nc: int, imgsz: int) -> dict:
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import YAML
    from ultralytics.utils.torch_utils import get_flops

    cfg = YAML.load(_common.resolve(yaml_path), append_filename=True)
    cfg["scale"] = scale
    with contextlib.redirect_stdout(io.StringIO()):
        model = DetectionModel(cfg, nc=nc, verbose=False)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    gflops = get_flops(model, imgsz)
    if gflops is None:  # thop missing -> fall back to the torch profiler based counter
        from ultralytics.utils.torch_utils import get_flops_with_torch_profiler

        gflops = get_flops_with_torch_profiler(model, imgsz)
    return {"model": Path(yaml_path).stem, "yaml": yaml_path, "params_M": round(params, 2), "gflops": round(float(gflops), 1)}


def main() -> int:
    args = build_parser().parse_args()
    _common.setup_path()

    rows = [measure(m, args.scale, args.nc, args.imgsz) for m in args.models]

    width = max(len(r["model"]) for r in rows) + 2
    print(f"{'model':{width}s}{'params (M)':>12s}{'GFLOPs':>10s}")
    for r in rows:
        print(f"{r['model']:{width}s}{r['params_M']:12.2f}{r['gflops']:10.1f}")

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
