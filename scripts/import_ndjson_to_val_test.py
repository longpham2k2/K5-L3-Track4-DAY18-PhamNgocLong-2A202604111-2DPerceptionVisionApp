"""Chuyển nhãn từ Ultralytics NDJSON sang chuẩn YOLO và chia vào val/test.

- Giữ nguyên ảnh cùng chủ đề/bài đăng (cat-fear-*, cat-sleep-*) trong cùng 1 tập.
- Chia cân bằng: val (8 chó + 8 mèo), test (8 chó + 8 mèo).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NDJSON_PATH = ROOT / "dataset" / "cho-meo-xau-vietnam.ndjson"
RAW_DIR = ROOT / "raw_images"
IMG_DIR = ROOT / "dataset" / "images"
LBL_DIR = ROOT / "dataset" / "labels"

# Ánh xạ tên file trong ndjson sang tên file thực tế trong raw_images (nếu khác)
FILENAME_ALIASES = {
    "cat-in-collar-daomeo-2.jpg": "cat-in-collar-daomeo-2.jpeg",
}

# Nhóm cùng nguồn/bài đăng giữ cố định trong val hoặc test để tránh rò rỉ
VAL_FILES = {
    # Mèo (8 ảnh, giữ nguyên cụm cat-fear-8,9,10)
    "cat-fear-daomeo-8.jpg",
    "cat-fear-daomeo-9.jpg",
    "cat-fear-daomeo-10.jpg",
    "cat-in-bin-daomeo-1.jpg",
    "cat-in-collar-daomeo-2.jpg",
    "cat-in-monk-daomeo-5.jpg",
    "cat-lying-down-daomeo-6.jpg",
    "cat-changing-color-daomeo-11.jpg",
    # Chó (8 ảnh)
    "dog-choxauvietnam-1.jpg",
    "dog-choxauvietnam-2.jpg",
    "dog-choxauvietnam-3.jpg",
    "dog-choxauvietnam-4.jpg",
    "dog-choxauvietnam-5.jpg",
    "dog-choxauvietnam-6.jpg",
    "dog-choxauvietnam-7.jpg",
    "dog-choxauvietnam-8.jpg",
}


def main() -> None:
    lines = NDJSON_PATH.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    image_records = [r for r in records if r.get("type") == "image"]

    counts = {"val": 0, "test": 0}
    for rec in image_records:
        ndjson_name = rec["file"]
        raw_name = FILENAME_ALIASES.get(ndjson_name, ndjson_name)
        src_img = RAW_DIR / raw_name
        if not src_img.exists():
            raise FileNotFoundError(f"Không tìm thấy ảnh nguồn: {src_img}")

        split = "val" if ndjson_name in VAL_FILES else "test"
        stem = Path(ndjson_name).stem
        dst_img = IMG_DIR / split / f"{stem}{src_img.suffix.lower()}"
        dst_lbl = LBL_DIR / split / f"{stem}.txt"

        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(src_img, dst_img)

        boxes = rec.get("annotations", {}).get("boxes", [])
        yolo_lines = [
            f"{int(cls_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
            for cls_id, cx, cy, w, h in boxes
        ]
        dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        counts[split] += 1

    print(f"Hoàn tất chuyển 32 ảnh từ NDJSON: val = {counts['val']} ảnh, test = {counts['test']} ảnh.")


if __name__ == "__main__":
    main()
