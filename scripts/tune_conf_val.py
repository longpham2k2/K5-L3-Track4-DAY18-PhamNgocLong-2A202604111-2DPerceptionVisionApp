"""Quét ngưỡng confidence trên tập val để chọn ngưỡng tối ưu (theo F1) và lưu models/conf.txt."""
from __future__ import annotations

from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "final.pt"
DATA_YAML = ROOT / "dataset" / "data.yaml"
CONF_OUT = ROOT / "models" / "conf.txt"

THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]


def main() -> None:
    model = YOLO(str(MODEL_PATH))
    best_conf = 0.25
    best_f1 = -1.0

    print("conf  |  P     |  R     |  F1    | mAP50  | mAP50-95")
    print("-" * 55)
    for conf in THRESHOLDS:
        metrics = model.val(
            data=str(DATA_YAML),
            split="val",
            conf=conf,
            imgsz=640,
            verbose=False,
            plots=False,
        )
        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        print(f"{conf:.2f}  | {p:.4f} | {r:.4f} | {f1:.4f} | {map50:.4f} | {map50_95:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_conf = conf

    CONF_OUT.write_text(f"{best_conf:.2f}\n", encoding="utf-8")
    print(f"\nĐã chọn conf = {best_conf:.2f} (F1 trên val = {best_f1:.4f}) -> {CONF_OUT}")


if __name__ == "__main__":
    main()
