"""Tải có chọn lọc ảnh chó (cho) và mèo (meo) từ COCO 2017 kèm nhãn YOLO.

Mặc định chỉ tải file annotations (~241 MB) rồi tải các ảnh chứa chó/mèo
(ưu tiên cân bằng: ảnh chỉ có chó, chỉ có mèo, và ảnh có cả hai) vào
dataset/images/train và tạo nhãn YOLO tương ứng ở dataset/labels/train.
"""
from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "raw_images" / "_coco_cache"
IMG_OUT = ROOT / "dataset" / "images" / "train"
LBL_OUT = ROOT / "dataset" / "labels" / "train"

# Khớp với dataset/data.yaml: 0 = cho, 1 = meo
COCO_TO_YOLO = {"dog": 0, "cat": 1}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as f:
        while chunk := resp.read(1024 * 256):
            f.write(chunk)


def load_annotations(split: str) -> dict:
    zip_path = CACHE_DIR / "annotations_trainval2017.zip"
    json_member = f"annotations/instances_{split}2017.json"
    json_path = CACHE_DIR / f"instances_{split}2017.json"

    if not json_path.exists():
        print(f"Đang tải {ANNOTATIONS_URL} (~241 MB)...")
        download_file(ANNOTATIONS_URL, zip_path)
        print(f"Đang giải nén {json_member}...")
        with zipfile.ZipFile(zip_path) as zf, zf.open(json_member) as src:
            json_path.write_bytes(src.read())

    print(f"Đang đọc {json_path.name}...")
    return json.loads(json_path.read_text(encoding="utf-8"))


def coco_to_yolo_line(cls_id: int, bbox: list[float], img_w: int, img_h: int) -> str | None:
    x, y, w, h = bbox
    if w <= 1 or h <= 1 or img_w <= 0 or img_h <= 0:
        return None
    cx = max(0.0, min(1.0, (x + w / 2.0) / img_w))
    cy = max(0.0, min(1.0, (y + h / 2.0) / img_h))
    nw = max(0.0, min(1.0, w / img_w))
    nh = max(0.0, min(1.0, h / img_h))
    return f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def select_images(data: dict, limit: int, seed: int) -> tuple[dict[int, dict], dict[int, list[str]]]:
    cat_map = {
        c["id"]: COCO_TO_YOLO[c["name"]]
        for c in data["categories"]
        if c["name"] in COCO_TO_YOLO
    }
    images = {img["id"]: img for img in data["images"]}
    anns_by_img: dict[int, list[str]] = defaultdict(list)
    classes_by_img: dict[int, set[int]] = defaultdict(set)

    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        cls_id = cat_map.get(ann["category_id"])
        if cls_id is None:
            continue
        img = images.get(ann["image_id"])
        if not img:
            continue
        line = coco_to_yolo_line(cls_id, ann["bbox"], img["width"], img["height"])
        if line:
            anns_by_img[img["id"]].append(line)
            classes_by_img[img["id"]].add(cls_id)

    both_ids = [i for i, cs in classes_by_img.items() if cs == {0, 1}]
    dog_ids = [i for i, cs in classes_by_img.items() if cs == {0}]
    cat_ids = [i for i, cs in classes_by_img.items() if cs == {1}]

    rng = random.Random(seed)
    rng.shuffle(both_ids)
    rng.shuffle(dog_ids)
    rng.shuffle(cat_ids)

    n_both = min(len(both_ids), limit // 3)
    rem = limit - n_both
    n_dog = min(len(dog_ids), rem // 2)
    n_cat = min(len(cat_ids), rem - n_dog)

    selected_ids = both_ids[:n_both] + dog_ids[:n_dog] + cat_ids[:n_cat]
    print(
        f"Đã chọn {len(selected_ids)} ảnh từ COCO "
        f"(cả chó & mèo: {n_both}, chỉ chó: {n_dog}, chỉ mèo: {n_cat})"
    )
    selected_imgs = {i: images[i] for i in selected_ids}
    selected_anns = {i: anns_by_img[i] for i in selected_ids}
    return selected_imgs, selected_anns


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải ảnh chó/mèo từ COCO 2017 sang định dạng YOLO")
    parser.add_argument("--split", default="train", choices=["train", "val"], help="Tập COCO nguồn")
    parser.add_argument("--limit", type=int, default=300, help="Số ảnh tối đa cần tải")
    parser.add_argument("--seed", type=int, default=42, help="Seed chọn ngẫu nhiên")
    parser.add_argument("--workers", type=int, default=12, help="Số luồng tải song song")
    args = parser.parse_args()

    IMG_OUT.mkdir(parents=True, exist_ok=True)
    LBL_OUT.mkdir(parents=True, exist_ok=True)

    data = load_annotations(args.split)
    imgs, anns = select_images(data, args.limit, args.seed)

    ok = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for img_id, img in imgs.items():
            stem = f"coco_{Path(img['file_name']).stem}"
            img_dest = IMG_OUT / f"{stem}.jpg"
            lbl_dest = LBL_OUT / f"{stem}.txt"
            lbl_dest.write_text("\n".join(anns[img_id]) + "\n", encoding="utf-8")
            futures[pool.submit(download_file, img["coco_url"], img_dest)] = stem

        for idx, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
                ok += 1
            except Exception as exc:
                failed += 1
                stem = futures[fut]
                (LBL_OUT / f"{stem}.txt").unlink(missing_ok=True)
                print(f"Lỗi tải {stem}: {exc}")
            if idx % 50 == 0 or idx == len(futures):
                print(f"Tiến độ: {idx}/{len(futures)} (thành công: {ok}, lỗi: {failed})")

    print(f"Hoàn tất! Ảnh lưu tại {IMG_OUT}, nhãn tại {LBL_OUT}.")


if __name__ == "__main__":
    main()
