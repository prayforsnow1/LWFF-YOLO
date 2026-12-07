"""Shared helpers for the scripts in this folder.

The repository ships its own patched copy of the Ultralytics package
(``ultralytics/``, version 8.3.163 + the LWFF-YOLO patch), so every script
prepends the repository root to ``sys.path`` and therefore imports the local
source tree instead of a pip-installed ``ultralytics``.

The two paper-specific loss terms (NWD assignment + Shape-IoU regression) are
read by ``ultralytics/utils/loss.py`` from the environment; :func:`apply_loss_switches`
converts the command-line switches into those environment variables.
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def add_cdc_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the CDC switch shared by train/val/predict.

    The flag below selects Eq. (2)-(4) of the paper.
    """
    parser.add_argument("--paper-cdc", action="store_true",
                        help="use the CDC forward of Eq. (2)-(4)")
    return parser


def apply_cdc_switch(args: argparse.Namespace) -> None:
    """Export ``--paper-cdc`` to the environment read by ``ultralytics/nn/modules/conv.py``."""
    os.environ["LWFF_CDC_LEGACY"] = "0" if getattr(args, "paper_cdc", False) else "1"


def add_loss_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the NWD / Shape-IoU switches shared by train/val scripts.

    The defaults are ``None`` on purpose: when a flag is omitted the value declared in the
    ``loss:`` block of the model YAML is used, and only then the paper defaults (1.0 / 12.8 / 1.5).
    The full model and the ``+NWD+ShapeIoU`` row declare those values in their YAML; a YAML
    without a ``loss:`` block (the official baselines, the comparison baselines other than
    ours) therefore trains with both terms **off**, which is what those rows need.
    """
    g = parser.add_argument_group("LWFF-YOLO loss switches (paper Section 3.4)")
    g.add_argument("--nwd-weight", type=float, default=None,
                   help="overlap term of the assignment score: 1.0 = NWD replaces IoU (paper Eq. 14), "
                        "(0, 1) = blend with IoU, 0 = off. Default: the `loss.nwd_weight` of the YAML, else 0")
    g.add_argument("--nwd-c", type=float, default=None,
                   help="normalisation constant C of the NWD (paper Eq. 13). Default: 12.8")
    g.add_argument("--shape-iou-scale", type=float, default=None,
                   help="scale factor s of Shape-IoU (paper Section 3.4); <= 0 = stock CIoU. "
                        "Default: the `loss.shape_iou_scale` of the YAML, else 0")
    return parser


def load_yaml_loss(model_path: str) -> dict:
    """Read the optional ``loss:`` block of a model YAML (returns ``{}`` when absent)."""
    if not str(model_path).endswith((".yaml", ".yml")):
        return {}
    try:
        import yaml as _yaml

        cfg = _yaml.safe_load(Path(model_path).read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    loss = cfg.get("loss") or {}
    return loss if isinstance(loss, dict) else {}


def apply_loss_switches(args: argparse.Namespace, yaml_loss: dict | None = None) -> None:
    """Export the loss switches to the environment before the model/loss is built.

    Precedence: command line > ``loss:`` block of the model YAML > paper default.
    """
    yaml_loss = yaml_loss or {}
    nwd = args.nwd_weight if args.nwd_weight is not None else yaml_loss.get("nwd_weight", 0.0)
    nwd_c = args.nwd_c if args.nwd_c is not None else yaml_loss.get("nwd_c", 12.8)
    siou = args.shape_iou_scale if args.shape_iou_scale is not None else yaml_loss.get("shape_iou_scale", 0.0)
    os.environ["LWFF_NWD_WEIGHT"] = str(nwd)
    os.environ["LWFF_NWD_C"] = str(nwd_c)
    os.environ["LWFF_SHAPE_IOU_SCALE"] = str(siou)


def setup_path() -> None:
    """Make ``import ultralytics`` resolve to the patched source tree of this repository."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def resolve(path: str) -> str:
    """Resolve a path relative to the current directory first, then to the repository root."""
    p = Path(path)
    if p.exists() or p.is_absolute():
        return str(p)
    candidate = REPO_ROOT / p
    return str(candidate) if candidate.exists() else str(p)


def report(name: str, metrics) -> dict:
    """Normalise an Ultralytics ``DetMetrics`` object into a dict of percentages."""
    return {
        "model": name,
        "P": round(float(metrics.box.mp) * 100, 2),
        "R": round(float(metrics.box.mr) * 100, 2),
        "mAP50": round(float(metrics.box.map50) * 100, 2),
        "mAP50-95": round(float(metrics.box.map) * 100, 2),
    }


def enable_legacy_compat() -> None:
    """Register the class names that old checkpoints pickle.

    Some ``best.pt`` files were written by an earlier revision of the code, which used the
    module names below:

    ``ultralytics.nn.modules.block.C3k2_PConv_Ghost``, ``...block.Fusion``,
    ``ultralytics.nn.modules.space_to_depth``, ``ultralytics.nn.modules.carafe``.

    Registering the aliases below before ``torch.load`` lets those checkpoints be opened
    without touching the pickled files.
    """
    import sys as _sys
    import types as _types

    from ultralytics.nn.modules import baseline_ops
    from ultralytics.nn.modules import block as _block

    if not hasattr(_block, "Fusion"):
        _block.Fusion = baseline_ops.Fusion
    if not hasattr(_block, "C3k2_PConv_Ghost"):
        _block.C3k2_PConv_Ghost = _block.C3k2_PConv
    if not hasattr(_block, "PConvGhostBottleneck"):
        _block.PConvGhostBottleneck = _block.PConvBottleneck

    for name, attr in (("space_to_depth", "space_to_depth"), ("carafe", "CARAFE")):
        mod_name = f"ultralytics.nn.modules.{name}"
        if mod_name not in _sys.modules:
            mod = _types.ModuleType(mod_name)
            setattr(mod, attr, getattr(baseline_ops, attr))
            _sys.modules[mod_name] = mod
