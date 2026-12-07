# Implementation notes — where each module of the paper lives

All file:line references point into the source tree shipped with this repository
(`ultralytics/`, based on Ultralytics **8.3.163**). The complete patch against
that release is in [`patches/lwff_yolo.patch`](../patches/lwff_yolo.patch);
a per-file summary is in [`CHANGES.md`](CHANGES.md).

| Paper element | Class / function | File | Line |
|---|---|---|---|
| CDC (Eq. 2–4, contribution 1) | `CDC` | `ultralytics/nn/modules/conv.py` | 43 |
| EMA (Eq. 5–6, contribution 1) | `EMA` | `ultralytics/nn/modules/block.py` | 1556 |
| GatedFusion (Eq. 7–9, contribution 1) | `GatedFusion` | `ultralytics/nn/modules/conv.py` | 76 |
| DySample (Eq. 10–11, contribution 2) | `DySample` | `ultralytics/nn/modules/conv.py` | 92 |
| NWD (Eq. 12–14, contribution 2) | `nwd`, `wasserstein_distance` | `ultralytics/utils/metrics.py` | 181, 170 |
| NWD inside the assigner (Eq. 14) | `TaskAlignedAssigner.iou_calculation` | `ultralytics/utils/tal.py` | 204 |
| Shape-IoU (Eq. 15, contribution 2) | `bbox_iou(..., ShapeIoU=True, scale=s)` | `ultralytics/utils/metrics.py` | 76 |
| Shape-IoU inside the loss | `BboxLoss(shape_iou_scale=...)` | `ultralytics/utils/loss.py` | 117 |
| PConv / C3k2_PConv (Eq. 17, contribution 3) | `PConv`, `PConvBottleneck`, `C3k2_PConv` | `conv.py` 121, `block.py` 1133/1146 |
| *(baselines only)* CARAFE / SPD / EPAN fusion | `CARAFE`, `space_to_depth`, `Fusion` | `ultralytics/nn/modules/baseline_ops.py` | 28 / 41 / 80 |

---

## 1. CDC — Central Difference Convolution (Eq. 2–4)

The module evaluates Eq. (2)–(4) of the paper:

```text
w_sum      = weight.sum((2, 3))                   #          Σ_p W(p)
out_center = F.conv2d(x, w_sum, stride=s)         #          (Σ_p W(p)) X(p0)
out_diff   = out_conv - out_center                # Eq. (3)  Y_diff = Σ_p W(p)[X(p0+p) - X(p0)]
y = act(bn((1 - theta) * out_conv + theta * out_diff))     # Eq. (4)  Y_CDC
```

`forward` implements the centre-weighted form by default, so the shipped `best.pt` files
evaluate directly; `--paper-cdc` selects the Eq. (3)–(4) form shown above.

* `theta` is λ of Eq. (4). **Default `theta = 0.5`, the value of §3.4.**
  `theta = 0` degenerates to a standard Conv, `theta = 1` keeps only the
  central-difference response. It can be overridden as the 9th positional
  argument in the model YAML:

  ```yaml
  - [-1, 1, CDC, [64, 3, 2, 1, None, 1, 1, True, 0.5]]   # c2, k, s, p, g, d, act, theta
  ```

* **The first two backbone convolutions are CDC** (§2.3, Fig. 2, Fig. 3(a)):
  `CDC[64,3,2]` on the P1/2 map (320×320) and `CDC[128,3,2]` on the P2/4 map
  (160×160). Both keep the channel counts and strides of the convolutions they
  replace, so the parameter count is that of the baseline.
* Because conveyor edges and reflections also produce strong differences, CDC
  is not a foreground discriminator by itself; EMA and GatedFusion follow it.

## 2. EMA — Efficient Multi-scale Attention

Axial (H/W) pooling → shared 1×1 → group norm → two 1×1 branches whose
attention maps are multiplied in the cross-spatial branch and summed with the
channel branch, then sigmoid-gated. `factor = 32` groups; `c1 == c2` is asserted.
Inserted between `SPPF` and `C2PSA` on the P5 feature map (deep, background
dominated features), so it recalibrates rather than adding spatial resolution.

## 3. GatedFusion — gated cross-scale fusion

Replaces the four `Concat` nodes of the FPN/PAN neck.

```
F_a = Conv1x1(F_a)            # channel alignment to C = max(C1, C2)
F_b = Conv1x1(F_b)
Y   = max( sigmoid(W_a F_a) ⊙ F_a ,  sigmoid(W_b F_b) ⊙ F_b )
```

Both inputs are projected to a common channel count (`C = max(C1, C2)`, applied by
`parse_model` in `nn/tasks.py`), each one is gated by its own sigmoid and the two
gated tensors are combined with an element-wise **maximum** (not a sum), which
keeps the stronger response of the two scales instead of averaging noise into it.

## 4. DySample — dynamic upsampling

A 1×1 convolution predicts `2·s²` offsets per pixel; after `pixel_shuffle` they
are used as a sampling grid for `F.grid_sample` (bilinear, border padding).
The base grid is the "half-pixel centre" grid of the target resolution, so with
zero-initialised offsets the layer starts from a bilinear interpolation of the
nearest-neighbour behaviour and then learns content-adaptive shifts. Replaces the
two `nn.Upsample(scale_factor=2)` layers of the FPN.

## 5. NWD sample assignment + Shape-IoU regression (Eq. 12–16)

Both are **loss-side** changes — no parameter and no inference cost (Table 2).

### NWD (Eq. 12–14)

* Boxes are modelled as 2-D Gaussians `N(centre, (w/2, h/2))`; the squared
  2nd-order Wasserstein distance is
  `W₂² = Δx² + Δy² + (Δw² + Δh²)/4` (`wasserstein_distance`), and
  `NWD = exp(-W₂/C)` (`nwd`, Eq. 13).
* **The overlap term of `TaskAlignedAssigner` is replaced by NWD** (Eq. 14):

  ```
  A_ij = p_ij ** alpha * NWD_ij ** beta          alpha = 0.5, beta = 6.0, top-k = 10
  ```

  i.e. `nwd_weight = 1.0` by default. Values in `(0, 1)` blend NWD with IoU and
  are kept only for ablation purposes; `0` reproduces the stock assigner (CIoU).
* Reported constants (the paper asks for them explicitly): `C = 12.8`,
  `alpha = 0.5`, `beta = 6.0`, `tal_topk = 10`; all fixed across comparisons.

### Shape-IoU (Eq. 15)

`bbox_iou(..., ShapeIoU=True, scale=s)` returns the IoU-like similarity
`IoU − D − 0.5·Ω`, so that `1 − value` is exactly Eq. (15):

```
ww = 2·w_gt**s / (w_gt**s + h_gt**s)          # shape weights of the GT box
hh = 2·h_gt**s / (w_gt**s + h_gt**s)
D  = ( hh·Δx_c² + ww·Δy_c² ) / (cw² + ch²)     # shape-weighted centre distance
Ω  = (1 − e^(−ow))⁴ + (1 − e^(−oh))⁴          # width / height penalty
ow = hh·|w − w_gt| / max(w, w_gt),  oh = ww·|h − h_gt| / max(h, h_gt)
```

`cw, ch` are the width/height of the smallest enclosing box. **Default `s = 1.5`,
the value of §3.4.** With `--shape-iou-scale 0` (or any value ≤ 0) the regression
term falls back to the stock **CIoU**, which is what the baseline rows use.

### Switches

`ultralytics/utils/loss.py` reads three environment variables when the loss is
constructed (defaults = the paper settings):

| variable | default | meaning |
|---|---|---|
| `LWFF_NWD_WEIGHT` | 1.0 | overlap term: 1.0 = NWD replaces IoU (Eq. 14), (0,1) = blend, 0 = off |
| `LWFF_NWD_C` | 12.8 | NWD normalisation constant `C` (Eq. 13) |
| `LWFF_SHAPE_IOU_SCALE` | 1.5 | Shape-IoU scale `s`; ≤ 0 = stock CIoU |

All scripts expose them as `--nwd-weight / --nwd-c / --shape-iou-scale`, e.g.

```bash
python scripts/train.py --model ultralytics/cfg/models/11/yolo11n.yaml \
    --nwd-weight 0 --shape-iou-scale 0 --name baseline
```

The switches let a single source tree reproduce every row of Table 1 (paper settings for
the full model and the "+NWD+ShapeIoU" row, both terms off for the rows that do
not contain these modules).

## 6. PConv / C3k2_PConv — partial convolution (Eq. 17)

`PConv` splits the channels of a feature map into a spatially processed part
(`αC` channels, 3×3 conv + BN + SiLU) and an untouched identity part
(`(1-α)C` channels), then concatenates them (Eq. 17): the convolution cost scales
roughly with `α²` while all channels are preserved. `C3k2_PConv` keeps the
exterior `C2f`/C3k2 topology and swaps every internal `Bottleneck` for a
`PConvBottleneck` (1×1 projection → PConv). α is the second argument in the YAML
(`C3k2_PConv, [256, 0.25]` ⇒ `c2 = 256·width`, `α = 0.25`).

α = 0.5 as in §3.4 in the neck and in the P4/P5 backbone stages; the two
shallowest backbone stages use α = 0.25, which is the setting that reproduces the
2.59 M / 6.8 GFLOPs of Table 2
