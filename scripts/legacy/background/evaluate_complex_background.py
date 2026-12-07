"""
Background-robustness evaluation (Section 3.7 / Table 5)
========================================================
Runs each of the four background subsets through YOLO11n and LWFF-YOLO (three seeds each)
and reports P / R / mAP@50 / mAP@50:95, one row per model run x subset.

Notes:
  * model, subset and output paths are relative to the repository root;
  * the repository root is prepended to sys.path, so the vendored ultralytics 8.3.163 is
    used instead of any pip-installed version;
  * the output defaults to results/complex_background_results.csv.

Usage (from the repository root):
    python scripts/legacy/background/evaluate_complex_background.py \
        --data-dir datasets/subsets \
        --out results/complex_background_results.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))          # use the vendored ultralytics

from ultralytics import YOLO  # noqa: E402

SUBSETS = {
    "Low-interference": "low_interference.yaml",
    "Texture interference": "texture.yaml",
    "Reflection/low contrast": "reflection_lowcontrast.yaml",
    "High-density clutter": "high_density.yaml",
}

DEFAULT_MODELS = {
    "YOLO11n": [
        "results/logs/YOLOv11_baseline/weights/best.pt",
        "results/logs/YOLOv11_baseline2/weights/best.pt",
        "results/logs/YOLOv11_baseline3/weights/best.pt",
    ],
    "LWFF-YOLO": [
        "results/logs/lwff_yolo/weights/best.pt",
        "results/logs/lwff_yolo2/weights/best.pt",
        "results/logs/lwff_yolo3/weights/best.pt",
    ],
}


def resolve(p: str) -> Path:
    """Relative paths are resolved against the current directory, then the repository root."""
    q = Path(p)
    if q.is_absolute():
        return q
    return q if q.exists() else REPO_ROOT / q


def _subset_image_root(yaml_path: Path) -> Path | None:
    """Read the images directory out of a subset YAML for an existence check."""
    import yaml

    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    root = cfg.get("path", "")
    rel = cfg.get("val", "images")
    base = Path(root)
    if not base.is_absolute():
        base = REPO_ROOT / "datasets" / base
    return base / rel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="datasets/subsets",
                    help="directory holding the four subset YAMLs and their image folders")
    ap.add_argument("--out", default="results/complex_background_results.csv")
    ap.add_argument("--models", nargs="+", default=None,
                    help="optional list of best.pt files; --label is used as the model name")
    ap.add_argument("--label", default="model")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--max-det", type=int, default=100)
    args = ap.parse_args()

    data_dir = resolve(args.data_dir)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    models = {args.label: args.models} if args.models else DEFAULT_MODELS

    rows = []
    for mname, paths in models.items():
        for p in paths:
            ck = resolve(p)
            if not ck.exists():
                print(f"[skip] checkpoint not found: {ck}")
                continue
            run_name = ck.parent.parent.name
            model = YOLO(str(ck))
            for sname, syaml in SUBSETS.items():
                y = data_dir / syaml
                if not y.exists():
                    print(f"[skip] subset YAML not found: {y}")
                    continue
                img_root = _subset_image_root(y)
                if img_root is None or not any(img_root.glob("*")):
                    print(f"[skip] subset image folder is empty: {sname}\n"
                          f"        run: python scripts/legacy/background/split_subsets.py")
                    continue
                m = model.val(data=str(y), imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                              max_det=args.max_det, verbose=False, plots=False)
                p_, r_, m50, m5095 = m.box.mp, m.box.mr, m.box.map50, m.box.map
                print(f"{mname:10s} | {run_name:22s} | {sname:24s} | "
                      f"P={p_:.4f} R={r_:.4f} mAP50={m50:.4f} mAP50-95={m5095:.4f}")
                rows.append([mname, run_name, sname, f"{p_:.4f}", f"{r_:.4f}",
                             f"{m50:.4f}", f"{m5095:.4f}"])

    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Run", "Background", "P", "R", "mAP50", "mAP50-95"])
        w.writerows(rows)
    print(f"\nsaved: {out}")
    print("Average by Model + Background to fill Table 5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
