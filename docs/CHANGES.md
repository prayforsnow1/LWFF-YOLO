# What this repository changes in Ultralytics

Base release: **ultralytics 8.3.163** (`ultralytics/__init__.py` → `__version__`).
The whole package is vendored so that the exact operators used in the paper are
available without patching `site-packages`. The complete unified diff is
[`patches/lwff_yolo.patch`](../patches/lwff_yolo.patch): apply it to a clean
**ultralytics 8.3.163 source** (`git apply -p1` / `patch -p1` from the directory
that contains `ultralytics/`) to obtain exactly the tree shipped here — 9 files,
+530 −14 lines. It is *not* meant to be applied on top of this repository (the
changes are already in `ultralytics/`), only to re-create or review the patch.

| file | + / − | what changed |
|---|---|---|
| `nn/modules/conv.py` | +123 / −0 | `CDC` (Eq. 2–4), `GatedFusion`, `DySample`, `PConv`; exported in `__all__` |
| `nn/modules/block.py` | +58 / −1 | `PConvBottleneck`, `C3k2_PConv`, `EMA`; imports `PConv` from `conv.py` |
| `nn/modules/__init__.py` | +21 / −1 | re-exports the six new modules + the three baseline operators |
| `nn/modules/baseline_ops.py` | +123 / −0 | **new file** — `CARAFE`, `space_to_depth`, `Fusion` (comparison baselines only) |
| `nn/tasks.py` | +32 / −0 | registers the new modules in `parse_model()` (see below) |
| `utils/loss.py` | +42 / −5 | `BboxLoss(shape_iou_scale=…)` with CIoU fallback, NWD / Shape-IoU switches |
| `utils/tal.py` | +31 / −6 | `TaskAlignedAssigner.iou_calculation`: NWD **replaces** the overlap term (Eq. 14) |
| `utils/metrics.py` | +41 / −1 | `ShapeIoU` branch `IoU − D − 0.5Ω` (Eq. 15), `wasserstein_distance`, `nwd` |
| `cfg/models/11/yolo11n-lwff.yaml` | +59 / −0 | **new file** — the model of the paper (Fig. 2) |

No other file of the package is modified, and no file of the upstream package is
deleted (the complete package is shipped, so `python scripts/train.py` uses this
tree thanks to `sys.path` insertion of the repository root).

## `parse_model()` registration (`nn/tasks.py`)

| module | registration | channel handling |
|---|---|---|
| `CDC` | `base_modules` | like `Conv` (`args = [c1, c2, *rest]`) |
| `C3k2_PConv` | `base_modules`, `repeat_modules`, `legacy = False` | repeat count inserted (`args.insert(2, n)`), 2nd arg = α |
| `EMA` | `base_modules` | `c1 == c2`; no repeats |
| `GatedFusion` | own branch | `args = [[ch[x] for x in f], max(ch[x] for x in f)]` |
| `DySample` | own branch | `args = [ch[f], scale]` |
| `CARAFE` | `base_modules` | `args = [c1, c2, kernel_size, up_factor]` |
| `space_to_depth` | own branch | `c2 = 4 · ch[f]` (channels ×4, resolution ÷2) |
| `Fusion` | own branch | `args[0]` is a **key of the YAML** (`fusion_mode: bifpn`), `c2 = ch[f[0]]` (or `Σch` for `concat`) |

## Loss switches

`utils/loss.py` now reads the three NWD / Shape-IoU switches from the
environment (`LWFF_NWD_WEIGHT`, `LWFF_NWD_C`, `LWFF_SHAPE_IOU_SCALE`) instead of
hard-coding `nwd_weight=1.0`, `nwd_C=12.8`, `shape_iou_scale=1.5`.
The defaults are unchanged, so training with no environment variable set
reproduces the published model exactly; setting them to `0` disables the two
terms, which is what the Table 1 rows without those modules need.
See [`MODULES.md`](MODULES.md#switches).

## Verifying the patch

```bash
# 1) the six custom modules are importable
python -c "from ultralytics.nn.modules import CDC, EMA, GatedFusion, DySample, PConv, C3k2_PConv; print('ok')"

# 2) the parameter / GFLOPs counts of the paper are reproduced
python scripts/complexity.py --models configs/lwff/yolo11n-lwff.yaml \
    configs/compare/yolo11n-sds.yaml ultralytics/cfg/models/11/yolo11.yaml
#   yolo11n-lwff    2.59 M   6.8 GFLOPs     (paper Table 2)
#   yolo11n-sds     2.98 M  14.9 GFLOPs     (paper Table 3)
#   yolo11          2.59 M   6.4 GFLOPs     (paper: 2.59 M / 6.4)
```
