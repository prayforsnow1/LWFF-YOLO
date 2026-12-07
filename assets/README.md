# assets — images only

## What is here

| file | source | size | file size | description |
|---|---|---|---|---|
| `architecture.png` | Fig. 2 of the paper (`fig01.pdf`) | 1800 x 798 | 396 KB | overall network architecture: backbone with two CDC layers, FPN+PAN neck with GatedFusion / DySample / C3k2_PConv, three detection heads, module legend, training pipeline (used on the README front page) |
| `qualitative.jpg` | Fig. 8 of the paper | 2200 x 804 | 473 KB | qualitative comparison: Original / YOLO8 / YOLO10 / YOLO11 / LWFF-YOLO |

> `architecture.png` is rendered from the vector source `fig01.pdf` at 220 dpi (2934 x 1300)
> and downscaled to 1800 px wide; `qualitative.jpg` was downscaled from 4072 x 1488.

## Rules

- images only, no code, no PDF/PPT sources;
- keep each file **below 500 KB** (both current files comply);
- no dataset samples (licence and size);
- reference them as `![architecture](architecture.png)`.
