import os
import ultralytics
from ultralytics import YOLO

print("Ultralytics:", ultralytics.__version__, os.path.dirname(ultralytics.__file__))

ver = tuple(int(x) for x in ultralytics.__version__.split(".")[:2])
if ver < (8, 4):
    raise RuntimeError("YOLO26 requires ultralytics>=8.4.0, current " + ultralytics.__version__)

model = YOLO("yolo26n.yaml")

model.train(
    data="/root/rivermind-data/yolo11_base/dataset/data.yaml",
        epochs=200,
        imgsz=640,
        batch=24,
        workers=10,
        amp=True,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        momentum=0.937,
        patience=30,
        weight_decay=0.001,
        warmup_epochs=7.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=True,
        seed=42,
        deterministic=True,
        pretrained=False,
        close_mosaic=15,
        dropout=0.1,
        mixup=0.05,
        cutmix=0.05,
        mosaic=0.7,
        erasing=0.15,
        auto_augment=None,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        conf=0.001,
        iou=0.45,
        max_det=100,
        project="runs",
    name="yolo26",
)
