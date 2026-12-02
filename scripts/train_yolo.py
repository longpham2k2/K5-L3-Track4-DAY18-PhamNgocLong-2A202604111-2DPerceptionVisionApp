"""Train mô hình YOLO phát hiện chó (cho) và mèo (meo) trên dataset/data.yaml.

Sau khi train xong, tự động chép log sang docs/train-log.csv và
checkpoint tốt nhất sang models/final.pt theo đúng chuẩn SUBMISSION.md.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "dataset" / "data.yaml"
DOCS_DIR = ROOT / "docs"
MODELS_DIR = ROOT / "models"


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Thiết bị train: {device}")

    model = YOLO("yolo26n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=20,
        imgsz=640,
        batch=16,
        device=device,
        project=str(ROOT / "runs" / "detect"),
        name="cho_meo_v1",
        exist_ok=True,
        seed=42,
    )

    save_dir = Path(results.save_dir)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    log_src = save_dir / "results.csv"
    weights_src = save_dir / "weights" / "best.pt"

    if log_src.exists():
        shutil.copy2(log_src, DOCS_DIR / "train-log.csv")
        print(f"Đã lưu log train tại: {DOCS_DIR / 'train-log.csv'}")
    if weights_src.exists():
        shutil.copy2(weights_src, MODELS_DIR / "final.pt")
        size_mb = (MODELS_DIR / "final.pt").stat().st_size / (1024 * 1024)
        print(f"Đã lưu weights tại: {MODELS_DIR / 'final.pt'} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
