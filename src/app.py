"""Giám sát và đếm chó/mèo bằng YOLO26n (2D Perception Vision App).

Tính năng:
- Dùng mô hình YOLO đã train (models/final.pt) với ngưỡng chốt trên val (models/conf.txt).
- Đếm riêng số lượng chó (cho) và mèo (meo) trong ảnh/khung hình.
- Cảnh báo khi phát hiện đồng thời cả chó và mèo (nguy cơ xung đột) hoặc khi có vật nuôi đi vào vùng cấm (ROI).
- Hỗ trợ chống chớp cảnh báo trên video/live feed (chỉ kích hoạt sau N=3 frame liên tiếp).
- Hỗ trợ Web UI single-gateway (ảnh, video, Live Camera) và CLI (--source, --webcam).
"""
from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import json
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "final.pt"
DEFAULT_CONF_FILE = ROOT / "models" / "conf.txt"

CLASS_NAMES = {0: "cho", 1: "meo"}
COLORS = {0: (230, 120, 20), 1: (30, 140, 255)}  # BGR: cho=xanh duong, meo=cam


def load_conf(conf_path: Path, override: float | None = None) -> float:
    if override is not None:
        return override
    if conf_path.exists():
        return float(conf_path.read_text(encoding="utf-8").strip())
    return 0.40


def analyze_frame(
    model: YOLO,
    frame: np.ndarray,
    conf: float,
    roi_norm: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Phân tích 1 khung hình: detect, đếm chó/mèo, kiểm tra vùng cấm ROI và cảnh báo."""
    h, w = frame.shape[:2]
    res = model.predict(frame, conf=conf, imgsz=640, verbose=False)[0]

    counts = {"cho": 0, "meo": 0}
    in_roi = []
    vis = frame.copy()

    DISPLAY_EN = {"cho": "Dog", "meo": "Cat"}
    DISPLAY_VI = {"cho": "chó", "meo": "mèo"}

    roi_px = None
    if roi_norm is not None:
        rx1 = int(roi_norm[0] * w)
        ry1 = int(roi_norm[1] * h)
        rx2 = int(roi_norm[2] * w)
        ry2 = int(roi_norm[3] * h)
        roi_px = (rx1, ry1, rx2, ry2)
        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 215, 255), 2)
        cv2.putText(vis, "RESTRICTED ZONE (ROI)", (rx1 + 6, max(22, ry1 + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)

    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls.item())
            score = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = CLASS_NAMES.get(cls_id, str(cls_id))
            counts[label] = counts.get(label, 0) + 1
            color = COLORS.get(cls_id, (0, 255, 0))

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                vis,
                f"{DISPLAY_EN.get(label, label)} {score:.2f}",
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )

            if roi_px is not None:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if roi_px[0] <= cx <= roi_px[2] and roi_px[1] <= cy <= roi_px[3]:
                    in_roi.append(label)

    alerts = []
    alerts_en = []
    if counts["cho"] > 0 and counts["meo"] > 0:
        alerts.append("CẢNH BÁO: Phát hiện cả chó và mèo cùng lúc")
        alerts_en.append("ALERT: Dog & Cat Together")
    if in_roi:
        roi_vi = ", ".join(DISPLAY_VI.get(x, x) for x in sorted(set(in_roi)))
        roi_en = ", ".join(DISPLAY_EN.get(x, x) for x in sorted(set(in_roi)))
        alerts.append(f"CẢNH BÁO VÙNG CẤM (ROI): Phát hiện {roi_vi} trong vùng cấm")
        alerts_en.append(f"ROI ALERT: {roi_en} inside zone")

    status_text = f"Dogs: {counts['cho']} | Cats: {counts['meo']}"
    banner_color = (0, 0, 210) if alerts_en else (40, 150, 40)
    cv2.rectangle(vis, (0, 0), (w, 44), banner_color, -1)
    banner_msg = f"{status_text}  ||  " + (" ; ".join(alerts_en) if alerts_en else "Status: Safe")
    cv2.putText(vis, banner_msg[:90], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    info = {
        "cho": counts["cho"],
        "meo": counts["meo"],
        "alerts": alerts,
        "in_roi": in_roi,
    }
    return vis, info


def run_webcam(
    model: YOLO,
    cam_index: int,
    conf: float,
    streak_n: int,
    roi_norm: tuple[float, float, float, float] | None,
) -> None:
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được camera #{cam_index}")
    print(f"Đang chạy Live Camera #{cam_index}. Nhấn 'q' hoặc Esc để thoát.")
    streak = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis, info = analyze_frame(model, frame, conf, roi_norm)
            streak = streak + 1 if info["alerts"] else 0
            if streak >= streak_n:
                cv2.putText(vis, f"CONFIRMED ALERT ({streak}f)", (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            cv2.imshow("Dog & Cat Live Monitor (Press q to quit)", vis)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_cli(
    model: YOLO,
    source: Path,
    out_dir: Path,
    conf: float,
    streak_n: int,
    roi_norm: tuple[float, float, float, float] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_exts = {".mp4", ".mov", ".avi", ".mkv"}

    if source.is_file() and source.suffix.lower() in video_exts:
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_video = out_dir / f"pred_{source.name}"
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        streak = 0
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            vis, info = analyze_frame(model, frame, conf, roi_norm)
            streak = streak + 1 if info["alerts"] else 0
            if streak >= streak_n:
                cv2.putText(vis, f"XAC NHAN CANH BAO ({streak} frames)", (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            writer.write(vis)
        cap.release()
        writer.release()
        print(f"Đã xử lý {frame_idx} frame -> {out_video}")
        return

    paths = [source] if source.is_file() else sorted(p for p in source.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for img_path in paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        vis, info = analyze_frame(model, frame, conf, roi_norm)
        out_img = out_dir / f"pred_{img_path.name}"
        cv2.imwrite(str(out_img), vis)
        print(f"{img_path.name}: cho={info['cho']}, meo={info['meo']}, alerts={info['alerts']} -> {out_img}")


def build_web_html(default_conf: float) -> str:
    return f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Giám sát và đếm chó/mèo bằng YOLO26n</title>
  <style>
    :root {{
      --bg: #0b1020;
      --card: rgba(19, 27, 46, 0.88);
      --border: rgba(148, 163, 184, 0.18);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --dog: #38bdf8;
      --cat: #fb923c;
      --ok: #34d399;
      --warn: #f43f5e;
      --accent: #6366f1;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: var(--text);
      background:
        radial-gradient(900px 500px at 15% -10%, rgba(99, 102, 241, 0.25), transparent),
        radial-gradient(800px 500px at 90% 10%, rgba(56, 189, 248, 0.18), transparent),
        var(--bg);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px 16px;
    }}
    .gateway {{
      width: 100%;
      max-width: 960px;
      background: var(--card);
      backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: 24px;
      padding: 28px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    }}
    .header {{ text-align: center; margin-bottom: 24px; }}
    .badge {{
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.04em;
      color: #c7d2fe;
      background: rgba(99, 102, 241, 0.18);
      border: 1px solid rgba(99, 102, 241, 0.35);
      padding: 5px 12px;
      border-radius: 999px;
      margin-bottom: 10px;
    }}
    h1 {{ margin: 0 0 8px; font-size: clamp(22px, 3.2vw, 32px); font-weight: 700; }}
    .sub {{ margin: 0; color: var(--muted); font-size: 15px; }}
    .grid {{
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 20px;
      align-items: start;
    }}
    @media (max-width: 780px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .panel {{
      background: rgba(15, 23, 42, 0.65);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px;
    }}
    .dropzone {{
      border: 2px dashed rgba(148, 163, 184, 0.35);
      border-radius: 14px;
      padding: 28px 16px;
      text-align: center;
      cursor: pointer;
      transition: border-color .2s, background .2s;
    }}
    .dropzone:hover, .dropzone.drag {{
      border-color: var(--accent);
      background: rgba(99, 102, 241, 0.08);
    }}
    .dropzone input {{ display: none; }}
    .drop-icon {{ font-size: 34px; margin-bottom: 8px; }}
    .drop-title {{ font-weight: 600; margin-bottom: 4px; }}
    .drop-hint {{ font-size: 13px; color: var(--muted); }}
    .controls {{ margin-top: 16px; display: flex; flex-direction: column; gap: 12px; }}
    .ctrl-row {{ display: flex; justify-content: space-between; align-items: center; font-size: 13px; color: var(--muted); }}
    input[type=range] {{ width: 100%; accent-color: var(--accent); }}
    .toggle {{ display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--text); cursor: pointer; }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
      margin-bottom: 14px;
    }}
    .stat {{
      background: rgba(15, 23, 42, 0.75);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 12px;
      text-align: center;
    }}
    .stat .num {{ font-size: 30px; font-weight: 800; line-height: 1.1; }}
    .stat .lbl {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
    .stat.dog .num {{ color: var(--dog); }}
    .stat.cat .num {{ color: var(--cat); }}
    .alert-box {{
      border-radius: 12px;
      padding: 10px 14px;
      font-size: 13.5px;
      font-weight: 500;
      margin-bottom: 14px;
      border: 1px solid var(--border);
      background: rgba(15, 23, 42, 0.7);
      color: var(--muted);
    }}
    .alert-box.ok {{ border-color: rgba(52, 211, 153, 0.35); background: rgba(52, 211, 153, 0.1); color: var(--ok); }}
    .alert-box.warn {{ border-color: rgba(244, 63, 94, 0.45); background: rgba(244, 63, 94, 0.14); color: #fda4af; }}
    .preview {{
      min-height: 300px;
      border-radius: 14px;
      background: rgba(2, 6, 23, 0.65);
      border: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      position: relative;
    }}
    .preview img {{ max-width: 100%; max-height: 480px; display: block; object-fit: contain; }}
    .placeholder {{ color: var(--muted); font-size: 14px; padding: 24px; text-align: center; }}
    .spinner {{
      display: none;
      position: absolute;
      inset: 0;
      background: rgba(11, 16, 32, 0.7);
      align-items: center;
      justify-content: center;
      font-weight: 600;
    }}
    .spinner.show {{ display: flex; }}
  </style>
</head>
<body>
  <main class="gateway">
    <div class="header">
      <div class="badge">YOLO26n · 2D Perception Vision App</div>
      <h1>Giám sát và đếm chó/mèo bằng YOLO26n</h1>
      <p class="sub">Ảnh của bạn có bao nhiêu chó và mèo? Kéo thả ảnh, video hoặc bật camera để đếm và kiểm tra cảnh báo tức thì.</p>
    </div>

    <div class="grid">
      <div class="panel">
        <label class="dropzone" id="dropzone">
          <input type="file" id="fileInput" accept="image/*,video/*">
          <div class="drop-icon">🐾</div>
          <div class="drop-title">Chọn ảnh hoặc video, hoặc kéo thả</div>
          <div class="drop-hint">Ảnh (JPG, PNG, WEBP) · Video (MP4, MOV, AVI)</div>
        </label>

        <div class="controls">
          <div>
            <div class="ctrl-row">
              <span>Ngưỡng tự tin (Confidence)</span>
              <strong id="confVal">{default_conf:.2f}</strong>
            </div>
            <input type="range" id="confSlider" min="0.15" max="0.85" step="0.05" value="{default_conf:.2f}">
          </div>
          <label class="toggle">
            <input type="checkbox" id="roiToggle" checked>
            <span>Bật vùng cấm kiểm soát (ROI)</span>
          </label>
          <button type="button" id="camBtn" style="margin-top:4px;padding:11px 14px;border:none;border-radius:10px;background:#6366f1;color:#fff;font-weight:600;font-size:14px;cursor:pointer;">
            📹 Bật Camera (Live)
          </button>
        </div>
      </div>

      <div class="panel">
        <div class="stats">
          <div class="stat dog"><div class="num" id="dogCount">–</div><div class="lbl">Chó (cho)</div></div>
          <div class="stat cat"><div class="num" id="catCount">–</div><div class="lbl">Mèo (meo)</div></div>
          <div class="stat"><div class="num" id="latencyMs">–</div><div class="lbl">Tốc độ (ms)</div></div>
        </div>
        <div class="alert-box" id="alertBox">Chưa có ảnh được phân tích.</div>
        <div class="preview">
          <span class="placeholder" id="placeholder">Ảnh hoặc video kết quả kèm bounding box sẽ hiển thị tại đây.</span>
          <img id="resultImg" alt="Kết quả phân tích" style="display:none">
          <video id="resultVid" controls autoplay loop muted playsinline style="display:none;max-width:100%;max-height:480px"></video>
          <div class="spinner" id="spinner">Đang nhận diện...</div>
        </div>
      </div>
    </div>
  </main>

  <script>
    const fileInput = document.getElementById('fileInput');
    const dropzone = document.getElementById('dropzone');
    const confSlider = document.getElementById('confSlider');
    const confVal = document.getElementById('confVal');
    const roiToggle = document.getElementById('roiToggle');
    const dogCount = document.getElementById('dogCount');
    const catCount = document.getElementById('catCount');
    const latencyMs = document.getElementById('latencyMs');
    const alertBox = document.getElementById('alertBox');
    const resultImg = document.getElementById('resultImg');
    const resultVid = document.getElementById('resultVid');
    const placeholder = document.getElementById('placeholder');
    const spinner = document.getElementById('spinner');
    const camBtn = document.getElementById('camBtn');

    let currentFile = null;
    let camStream = null;
    let camRunning = false;
    const camVideo = document.createElement('video');
    camVideo.playsInline = true;
    const camCanvas = document.createElement('canvas');

    function stopCamera() {{
      camRunning = false;
      if (camStream) {{
        camStream.getTracks().forEach(t => t.stop());
        camStream = null;
      }}
      camBtn.textContent = '📹 Bật Camera (Live)';
      camBtn.style.background = '#6366f1';
    }}

    camBtn.addEventListener('click', async () => {{
      if (camRunning) {{
        stopCamera();
        return;
      }}
      try {{
        camStream = await navigator.mediaDevices.getUserMedia({{ video: true, audio: false }});
        camVideo.srcObject = camStream;
        await camVideo.play();
        camRunning = true;
        currentFile = null;
        resultVid.style.display = 'none';
        placeholder.style.display = 'none';
        camBtn.textContent = '⏹ Dừng Camera';
        camBtn.style.background = '#e11d48';
        liveLoop();
      }} catch (err) {{
        alertBox.className = 'alert-box warn';
        alertBox.textContent = 'Không mở được camera: ' + err.message;
      }}
    }});

    async function liveLoop() {{
      const ctx = camCanvas.getContext('2d');
      while (camRunning) {{
        if (camVideo.videoWidth > 0 && camVideo.videoHeight > 0) {{
          camCanvas.width = camVideo.videoWidth;
          camCanvas.height = camVideo.videoHeight;
          ctx.drawImage(camVideo, 0, 0);
          const blob = await new Promise(r => camCanvas.toBlob(r, 'image/jpeg', 0.8));
          if (blob && camRunning) {{
            const fd = new FormData();
            fd.append('image', blob, 'webcam.jpg');
            fd.append('filename', 'webcam.jpg');
            fd.append('conf', confSlider.value);
            fd.append('roi', roiToggle.checked ? '1' : '0');
            try {{
              const res = await fetch('/api/analyze', {{ method: 'POST', body: fd }});
              const data = await res.json();
              if (res.ok && camRunning) {{
                dogCount.textContent = data.cho;
                catCount.textContent = data.meo;
                latencyMs.textContent = data.latency_ms;
                resultImg.src = 'data:image/jpeg;base64,' + data.image_b64;
                resultImg.style.display = 'block';
                if (data.alerts && data.alerts.length > 0) {{
                  alertBox.className = 'alert-box warn';
                  alertBox.textContent = data.alerts.join(' · ');
                }} else {{
                  alertBox.className = 'alert-box ok';
                  alertBox.textContent = `Live: ${{data.cho}} chó, ${{data.meo}} mèo · An toàn`;
                }}
              }}
            }} catch (_) {{}}
          }}
        }}
        await new Promise(r => setTimeout(r, 80));
      }}
    }}

    confSlider.addEventListener('input', () => {{
      confVal.textContent = parseFloat(confSlider.value).toFixed(2);
    }});
    confSlider.addEventListener('change', () => {{ if (currentFile) analyze(currentFile); }});
    roiToggle.addEventListener('change', () => {{ if (currentFile) analyze(currentFile); }});

    fileInput.addEventListener('change', (e) => {{
      if (e.target.files[0]) {{
        currentFile = e.target.files[0];
        analyze(currentFile);
      }}
    }});

    ['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, (e) => {{
      e.preventDefault();
      dropzone.classList.add('drag');
    }}));
    ['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, (e) => {{
      e.preventDefault();
      dropzone.classList.remove('drag');
    }}));
    dropzone.addEventListener('drop', (e) => {{
      const f = e.dataTransfer.files[0];
      if (f) {{
        currentFile = f;
        analyze(f);
      }}
    }});

    async function analyze(file) {{
      stopCamera();
      spinner.textContent = file.type.startsWith('video/') ? 'Đang xử lý video từng frame...' : 'Đang nhận diện...';
      spinner.classList.add('show');
      const fd = new FormData();
      fd.append('image', file);
      fd.append('filename', file.name || 'upload');
      fd.append('conf', confSlider.value);
      fd.append('roi', roiToggle.checked ? '1' : '0');
      try {{
        const res = await fetch('/api/analyze', {{ method: 'POST', body: fd }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Lỗi xử lý tệp');

        dogCount.textContent = data.cho;
        catCount.textContent = data.meo;
        latencyMs.textContent = data.latency_ms;
        placeholder.style.display = 'none';

        if (data.media_type === 'video') {{
          resultImg.style.display = 'none';
          resultVid.src = 'data:video/mp4;base64,' + data.video_b64;
          resultVid.style.display = 'block';
        }} else {{
          resultVid.style.display = 'none';
          resultImg.src = 'data:image/jpeg;base64,' + data.image_b64;
          resultImg.style.display = 'block';
        }}

        if (data.alerts && data.alerts.length > 0) {{
          alertBox.className = 'alert-box warn';
          alertBox.textContent = data.alerts.join(' · ');
        }} else {{
          alertBox.className = 'alert-box ok';
          alertBox.textContent = data.media_type === 'video'
            ? `Đã xử lý ${{data.frames}} frame · Tối đa ${{data.cho}} chó, ${{data.meo}} mèo · An toàn`
            : `Tổng cộng ${{data.cho + data.meo}} vật nuôi · Trạng thái: An toàn`;
        }}
      }} catch (err) {{
        alertBox.className = 'alert-box warn';
        alertBox.textContent = 'Lỗi: ' + err.message;
      }} finally {{
        spinner.classList.remove('show');
      }}
    }}
  </script>
</body>
</html>"""


def parse_multipart(body: bytes, content_type: str) -> dict[str, bytes]:
    boundary = content_type.split("boundary=")[-1].strip().encode("utf-8")
    fields: dict[str, bytes] = {}
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        header, payload = part.split(b"\r\n\r\n", 1)
        payload = payload.rsplit(b"\r\n", 1)[0]
        header_str = header.decode("utf-8", errors="ignore")
        if 'name="' in header_str:
            name = header_str.split('name="', 1)[1].split('"', 1)[0]
            fields[name] = payload
    return fields


def start_web(model: YOLO, default_conf: float, host: str, port: int) -> None:
    page_bytes = build_web_html(default_conf).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(page_bytes)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            fields = parse_multipart(body, self.headers.get("Content-Type", ""))
            img_bytes = fields.get("image")
            if not img_bytes:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Không đọc được file ảnh"}).encode("utf-8"))
                return

            conf = float(fields.get("conf", str(default_conf).encode()).decode() or default_conf)
            use_roi = fields.get("roi", b"1") == b"1"
            roi_norm = (0.2, 0.2, 0.8, 0.8) if use_roi else None
            filename = fields.get("filename", b"").decode("utf-8", errors="ignore").lower()
            is_video = Path(filename).suffix in {".mp4", ".mov", ".avi", ".mkv", ".webm"}

            if is_video:
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    in_vid = tmp_path / f"in{Path(filename).suffix}"
                    raw_out = tmp_path / "raw_out.mp4"
                    web_out = tmp_path / "web_out.mp4"
                    in_vid.write_bytes(img_bytes)

                    cap = cv2.VideoCapture(str(in_vid))
                    if not cap.isOpened():
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"error": "Không mở được file video"}).encode("utf-8"))
                        return

                    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

                    t0 = time.perf_counter()
                    frames, max_cho, max_meo, streak = 0, 0, 0, 0
                    confirmed_alerts: set[str] = set()
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        frames += 1
                        vis, info = analyze_frame(model, frame, conf, roi_norm=roi_norm)
                        max_cho = max(max_cho, info["cho"])
                        max_meo = max(max_meo, info["meo"])
                        if info["alerts"]:
                            streak += 1
                            if streak >= 3:
                                confirmed_alerts.update(info["alerts"])
                                cv2.putText(vis, f"CONFIRMED ALERT ({streak}f)", (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                        else:
                            streak = 0
                        writer.write(vis)
                    cap.release()
                    writer.release()

                    avg_ms = round(((time.perf_counter() - t0) * 1000) / max(1, frames))
                    if shutil.which("ffmpeg"):
                        subprocess.run(
                            ["ffmpeg", "-y", "-i", str(raw_out), "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(web_out)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                    final_vid = web_out if web_out.exists() and web_out.stat().st_size > 0 else raw_out
                    payload = {
                        "media_type": "video",
                        "frames": frames,
                        "cho": max_cho,
                        "meo": max_meo,
                        "alerts": sorted(confirmed_alerts),
                        "latency_ms": avg_ms,
                        "video_b64": base64.b64encode(final_vid.read_bytes()).decode("ascii"),
                    }
            else:
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Định dạng ảnh/video không hợp lệ"}).encode("utf-8"))
                    return

                t0 = time.perf_counter()
                vis, info = analyze_frame(model, frame, conf, roi_norm=roi_norm)
                latency_ms = round((time.perf_counter() - t0) * 1000)

                _, buf = cv2.imencode(".jpg", vis)
                payload = {
                    "media_type": "image",
                    "cho": info["cho"],
                    "meo": info["meo"],
                    "alerts": info["alerts"],
                    "latency_ms": latency_ms,
                    "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                }

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode("utf-8"))

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Đang chạy Web App tại http://{host}:{port} (Ctrl+C để dừng)")
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="App đếm và cảnh báo chó/mèo bằng YOLO")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--source", type=Path, default=None, help="Đường dẫn ảnh, thư mục hoặc video (chạy CLI)")
    parser.add_argument("--webcam", type=int, default=None, help="Chỉ số camera (vd: 0) để chạy live feed")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "app_out")
    parser.add_argument("--streak", type=int, default=3, help="Số frame liên tiếp để xác nhận cảnh báo trên video")
    parser.add_argument("--roi", type=float, nargs=4, default=[0.2, 0.2, 0.8, 0.8], help="Vùng cấm x1 y1 x2 y2 chuẩn hóa")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    conf = load_conf(DEFAULT_CONF_FILE, args.conf)
    model = YOLO(str(args.model))
    roi_norm = tuple(args.roi) if args.roi else None

    if args.webcam is not None:
        run_webcam(model, args.webcam, conf, args.streak, roi_norm)
    elif args.source is not None:
        run_cli(model, args.source, args.out, conf, args.streak, roi_norm)
    else:
        start_web(model, conf, args.host, args.port)


if __name__ == "__main__":
    main()
