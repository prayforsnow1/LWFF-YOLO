import sys

sys.path.insert(0, r"rivermind-data/LWFF-YOLO")  #  lwff  ultralytics8.3.163

from ultralytics import YOLO

def main():
    model = YOLO("yolo11-p2.yaml")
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
        seed=44,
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
        name="yolo11_p2",
    )

if __name__ == "__main__":
    main()
