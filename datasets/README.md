# datasets — where the data lives and how it is split (images are not shipped)

## 1. The three datasets

| dataset | used for | images | classes | split | template |
|---|---|---|---|---|---|
| SortWaste | main experiments (Tables 2-5) | 5,261 | 8 | 7 : 1.5 : 1.5 = 3,705 / 780 / 776 | `sortwaste.yaml` |
| VisDrone2019 | cross-dataset (Table 7) | official split | 10 | official train / val / test-dev | `visdrone2019.yaml` |
| Global Wheat Detection | cross-dataset (Table 7) | official split | 1 (`--single-cls`) | official train / test | `wheat.yaml` |

## 2. Layout

The datasets themselves are **not part of the repository** (standard practice); only the
YAML templates are:

```
datasets/
├── sortwaste.yaml        # main experiments (Tables 2-5): path / train / val / test / nc / names
├── visdrone2019.yaml     # cross-dataset (Table 7)
├── wheat.yaml            # cross-dataset (Table 7, add --single-cls when training)
├── subsets/              # the four background subsets of Table 5
│   ├── low_interference.yaml
│   ├── texture.yaml
│   ├── reflection_lowcontrast.yaml
│   ├── high_density.yaml
│   └── README.md         # splitting rules (thresholds), image counts, how to rebuild
└── README.md             # this file
```

`path` in every YAML is a **placeholder absolute path** such as `/path/to/SortWaste`.
Ultralytics resolves a relative `path` against its own `datasets_dir` setting, so **you must
edit this line on a new machine**:

```yaml
path: D:/datasets/SortWaste          # your local copy
train: train/images
val: val/images
test: test/images
```

Inside that directory use the standard YOLO layout:

```
<path>/train/images/*.png   <path>/train/labels/*.txt
<path>/val/images/*.png     <path>/val/labels/*.txt
<path>/test/images/*.png    <path>/test/labels/*.txt
```

## 3. What you have to prepare

| item | why it is missing | how to obtain it |
|---|---|---|
| images and labels | licence and size | download from the official sources (Section 4), arrange them as above, edit `path` |
| the four background subsets | they are derived from the test split | `python scripts/legacy/background/split_subsets.py` splits the test set and writes the YAMLs |
| VisDrone / Wheat annotation conversion | the official annotations are not YOLO format | VisDrone: `txt -> labels/*.txt` (drop the `ignore` regions); Wheat: `csv -> labels/*.txt` (train with `--single-cls`) |
| the fixed split | the paper uses 3,705 / 780 / 776 | reuse the same split; if you re-split, the test set must match the paper to reproduce Tables 2-5 |

## 4. Licence and sources

| dataset | source | licence |
|---|---|---|
| SortWaste | Inacio et al., WACV 2026 Workshops (DOI 10.1109/WACVW68408.2026.00065) | see dataset page |
| VisDrone2019 | https://github.com/VisDrone/VisDrone-Dataset | academic use |
| Global Wheat Detection | https://www.kaggle.com/c/global-wheat-detection | Kaggle competition terms |

## 5. Class order (SortWaste, identical to `data.yaml`)

```
0 pet                  1 pead (HDPE)          2 mixed_plastic_soft   3 ecal
4 metal                5 cardboard            6 mixed_plastic_rigid  7 pet_oleo
```

Abbreviations: SoftPlas = `mixed_plastic_soft`, HardPlas = `mixed_plastic_rigid`,
ECAL = `ecal`, HDPE = `pead`, PET = `pet`, PET Oil = `pet_oleo`.
