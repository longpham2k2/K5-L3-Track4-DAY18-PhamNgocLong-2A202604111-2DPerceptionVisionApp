"""Đo mô hình đã chốt trên tập test (1 lượt) và xuất ảnh các ca đoán sai để phân tích."""
from __future__ import annotations

from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "final.pt"
CONF_PATH = ROOT / "models" / "conf.txt"
DATA_YAML = ROOT / "dataset" / "data.yaml"
TEST_IMG_DIR = ROOT / "dataset" / "images" / "test"
TEST_LBL_DIR = ROOT / "dataset" / "labels" / "test"
METRICS_OUT = ROOT / "docs" / "test-metrics.txt"
ERRORS_DIR = ROOT / "docs" / "errors"

NAMES = {0: "cho", 1: "meo"}


def load_gt_boxes(lbl_path: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    conf = float(CONF_PATH.read_text(encoding="utf-8").strip())
    model = YOLO(str(MODEL_PATH))

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        conf=conf,
        imgsz=640,
        plots=False,
        verbose=True,
    )

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    lines = [
        f"Model: {MODEL_PATH.relative_to(ROOT)}",
        f"Confidence threshold (chot tren val): {conf:.2f}",
        f"Test images: {len(list(TEST_IMG_DIR.glob('*')))}",
        f"All -> Precision: {p:.4f}, Recall: {r:.4f}, F1: {f1:.4f}, mAP50: {map50:.4f}, mAP50-95: {map50_95:.4f}",
    ]
    for idx, cls_name in NAMES.items():
        if idx < len(metrics.box.p):
            lines.append(
                f"Class {cls_name} -> Precision: {float(metrics.box.p[idx]):.4f}, "
                f"Recall: {float(metrics.box.r[idx]):.4f}, "
                f"mAP50: {float(metrics.box.ap50[idx]):.4f}, "
                f"mAP50-95: {float(metrics.box.ap[idx]):.4f}"
            )

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)

    error_summaries: list[str] = []
    for img_path in sorted(TEST_IMG_DIR.glob("*")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = load_gt_boxes(TEST_LBL_DIR / f"{img_path.stem}.txt", w, h)
        pred_res = model.predict(str(img_path), conf=conf, imgsz=640, verbose=False)[0]
        pred_boxes = []
        if pred_res.boxes is not None:
            for b in pred_res.boxes:
                cls_id = int(b.cls.item())
                score = float(b.conf.item())
                x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                pred_boxes.append((cls_id, score, x1, y1, x2, y2))

        matched_gt = set()
        matched_pred = set()
        wrong_cls = []
        for gi, (g_cls, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
            best_pi, best_iou = -1, 0.0
            for pi, (p_cls, p_sc, px1, py1, px2, py2) in enumerate(pred_boxes):
                if pi in matched_pred:
                    continue
                val_iou = iou((gx1, gy1, gx2, gy2), (px1, py1, px2, py2))
                if val_iou > best_iou:
                    best_iou = val_iou
                    best_pi = pi
            if best_pi >= 0 and best_iou >= 0.50:
                p_cls = pred_boxes[best_pi][0]
                matched_gt.add(gi)
                matched_pred.add(best_pi)
                if p_cls != g_cls:
                    wrong_cls.append((NAMES[g_cls], NAMES[p_cls], pred_boxes[best_pi][1], best_iou))

        fn_count = len(gt_boxes) - len(matched_gt)
        fp_count = len(pred_boxes) - len(matched_pred)

        if fn_count > 0 or fp_count > 0 or wrong_cls:
            vis = img.copy()
            for g_cls, gx1, gy1, gx2, gy2 in gt_boxes:
                cv2.rectangle(vis, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (0, 200, 0), 3)
                cv2.putText(
                    vis,
                    f"GT: {NAMES[g_cls]}",
                    (int(gx1), max(24, int(gy1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 200, 0),
                    2,
                )
            for p_cls, p_sc, px1, py1, px2, py2 in pred_boxes:
                cv2.rectangle(vis, (int(px1), int(py1)), (int(px2), int(py2)), (0, 0, 230), 3)
                cv2.putText(
                    vis,
                    f"Pred: {NAMES[p_cls]} {p_sc:.2f}",
                    (int(px1), min(h - 10, int(py2) + 26)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 230),
                    2,
                )
            out_err = ERRORS_DIR / f"err_{img_path.stem}.jpg"
            cv2.imwrite(str(out_err), vis)
            desc = f"{img_path.name}: FN={fn_count}, FP={fp_count}, wrong_cls={wrong_cls}"
            error_summaries.append(desc)

    lines.append(f"\nSo anh co loi tren test: {len(error_summaries)}")
    lines.extend(f"- {s}" for s in error_summaries)
    METRICS_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
