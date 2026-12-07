#!/usr/bin/env python
"""Cross-Dataset Generalization Retention (CDGR) of Table 7.

CDGR is the geometric mean, over the K datasets that were trained and tested
independently, of the per-dataset ratio R_i = metric(ours, D_i) / metric(base, D_i):

    CDGR = (prod_i R_i) ** (1 / K)          (paper, Section 3.3)

Examples (the values of results/table6_cross_dataset.csv)
--------------------------------------------------------
python scripts/cdgr.py \
    --base 38.96 31.96 93.26 --ours 47.32 36.39 96.56 --metric mAP@50 \
    --datasets SortWaste VisDrone2019 GlobalWheat
python scripts/cdgr.py \
    --base 28.63 17.48 53.88 --ours 35.21 19.80 56.90 --metric mAP@50:95 \
    --datasets SortWaste VisDrone2019 GlobalWheat
"""

import argparse
import csv
import math
from pathlib import Path


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", nargs="+", type=float, required=True, help="baseline results, one per dataset")
    p.add_argument("--ours", nargs="+", type=float, required=True, help="LWFF-YOLO results, one per dataset")
    p.add_argument("--metric", default="mAP@50", help="metric name, for display/CSV only")
    p.add_argument("--datasets", nargs="+", default=None, help="dataset names for display")
    p.add_argument("--csv", default="")
    args = p.parse_args()

    if len(args.base) != len(args.ours):
        p.error("--base and --ours must have the same number of entries")
    names = args.datasets or [f"D{i + 1}" for i in range(len(args.base))]

    ratios = [o / b for o, b in zip(args.ours, args.base)]
    cdgr = geomean(ratios)

    print(f"{args.metric}:  {'dataset':14s} {'base':>8s} {'ours':>8s} {'ratio':>8s}")
    for name, b, o, r in zip(names, args.base, args.ours, ratios):
        print(f"{'':11s}{name:14s} {b:8.2f} {o:8.2f} {r:8.4f}")
    print(f"{'':11s}{'CDGR (geomean)':14s} {'':8s} {'':8s} {cdgr:8.4f}")

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "dataset", "base", "ours", "ratio"])
            for name, b, o, r in zip(names, args.base, args.ours, ratios):
                w.writerow([args.metric, name, b, o, round(r, 4)])
            w.writerow([args.metric, "CDGR", "", "", round(cdgr, 4)])
        print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
