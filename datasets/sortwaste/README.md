# datasets/sortwaste — COCO annotations for the DEIM row

The DEIM configuration in [`configs/compare/deim/`](../../configs/compare/deim/) reads its
annotations in COCO format, not YOLO `.txt`:

| split | images | boxes |
|---|---|---|
| `annotations/instances_train.json` | 3,705 | 61,842 |
| `annotations/instances_val.json` | 780 | 13,065 |
| `annotations/instances_test.json` | 776 | 12,618 |

Category ids are `0…7` and match `datasets/sortwaste.yaml`; `remap_mscoco_category` is off in
`configs/compare/deim/sortwaste_detection.yml`, so the ids are used as-is.

The `ann_file` entries of `sortwaste_detection.yml` are relative to the project root; if you
run DEIM from its own repository, pass absolute paths there.
