# Giám sát và đếm chó/mèo bằng YOLO26n

## 1. Ý tưởng
Ứng dụng dành cho chủ nuôi thú cưng, tiệm spa hoặc trạm cứu hộ cần theo dõi khu vực sinh hoạt (sân vườn, phòng khách, chuồng nuôi) qua camera/ảnh. Mô hình phát hiện đồng thời cả chó (`cho`) và mèo (`meo`) trong cùng khung hình, đếm số lượng từng loài và phát cảnh báo khi cả hai xuất hiện cùng lúc (nguy cơ xung đột) hoặc khi vật nuôi đi vào vùng cấm (ROI). Mục tiêu đánh giá ban đầu trên tập test tách riêng là đạt mAP50 ≥ 0.60 và Precision ≥ 0.70 để hạn chế báo giả.

## 2. Dữ liệu (data card)
Bộ dữ liệu gồm **332 ảnh** thuộc 2 lớp `0: cho` và `1: meo`, kết hợp hai nguồn tách bạch:
- **Tập `train` (300 ảnh):** Trích xuất có chọn lọc từ **COCO 2017 (`train2017`)** bằng [scripts/download_coco_dog_cat.py](scripts/download_coco_dog_cat.py), gồm 100 ảnh có cả chó và mèo, 100 ảnh chỉ có chó, 100 ảnh chỉ có mèo. License COCO 2017: **CC BY 4.0**.
- **Tập `val` (16 ảnh) và `test` (16 ảnh):** Tổng 32 ảnh tự sưu tầm từ hai nhóm Facebook công khai (`daomeo` cho mèo: 16 ảnh; `choxauvietnam` cho chó: 16 ảnh) và tự gán nhãn tay bounding box trên Ultralytics Platform ([dataset/cho-meo-xau-vietnam.ndjson](dataset/cho-meo-xau-vietnam.ndjson)), sau đó chuyển sang chuẩn YOLO bằng [scripts/import_ndjson_to_val_test.py](scripts/import_ndjson_to_val_test.py).
- **Chống rò rỉ dữ liệu & riêng tư:** Không trộn ảnh tự sưu tầm vào `train`. Trong 32 ảnh tự sưu tầm, các ảnh cùng ngữ cảnh/bài đăng (như cụm `cat-fear-daomeo-8, 9, 10` ở `val` và `cat-sleep-daomeo-3, 4` ở `test`) được giữ nguyên trong cùng một tập; mỗi tập `val` và `test` gồm đúng 8 ảnh chó và 8 ảnh mèo. Ảnh đều không chứa khuôn mặt người nhận diện được; ảnh tải từ Facebook chỉ dùng phục vụ học tập.

## 3. Model và train
- **Bài toán & mô hình:** Object Detection 2 lớp (`cho`, `meo`), fine-tune mô hình nhẹ `yolo26n.pt` (2.39M tham số, 5.4 GFLOPs) để chạy được thời gian thực trên CPU laptop mà không cần GPU rời.
- **Cấu hình & lý do chọn:** Train 20 epochs, `imgsz=640`, `batch=16`, `seed=42` bằng [scripts/train_yolo.py](scripts/train_yolo.py) trên CPU Apple M2 (~18.5 phút). Chọn `yolo26n` vì tốc độ suy luận nhanh (~37.6 ms/ảnh trên CPU) và kích thước weights nhỏ (`models/final.pt`, 5.20 MB).
- **Chọn ngưỡng trên `val`:** Quét ngưỡng confidence từ `0.15` đến `0.50` bằng [scripts/tune_conf_val.py](scripts/tune_conf_val.py) trên 16 ảnh `val`. Ngưỡng **`conf = 0.40`** đạt F1 cao nhất trên `val` (`0.7599`, Precision = `0.9375`, Recall = `0.6389`) và được lưu tại `models/conf.txt`.
- **Log train:** [docs/train-log.csv](docs/train-log.csv).

## 4. Đo trung thực
Đo một lượt duy nhất trên tập `test` tách riêng (16 ảnh, 18 đối tượng: 9 `cho`, 9 `meo`) với `models/final.pt` và ngưỡng đã chốt `conf = 0.40` bằng [scripts/eval_test.py](scripts/eval_test.py). Log chi tiết lưu tại [docs/test-metrics.txt](docs/test-metrics.txt).

Kết quả test: mAP50 = 0.456

- **Tổng (`all`):** Precision = `0.681`, Recall = `0.556`, F1 = `0.612`, mAP50 = `0.456`, mAP50-95 = `0.327`
- **Lớp `cho`:** Precision = `0.843`, Recall = `0.667`, mAP50 = `0.632`, mAP50-95 = `0.530`
- **Lớp `meo`:** Precision = `0.518`, Recall = `0.444`, mAP50 = `0.279`, mAP50-95 = `0.125`

### Phân tích các lỗi thật trên tập test (10/16 ảnh có lỗi)
1. **Nhầm `meo` thành `cho` khi cuộn tròn (`cat-sleeping-daomeo-13.jpg`):** Mô hình khoanh đúng vị trí (IoU = 0.91) nhưng đoán nhầm `cho` (0.78) do góc chụp từ trên xuống che mất hình dáng tai nhọn và mõm đặc trưng của mèo.
   ![Lỗi cat-sleeping-daomeo-13](docs/errors/err_cat-sleeping-daomeo-13.jpg)
2. **Nhầm `cho` thành `meo` do dáng ngồi tròn (`dog-choxauvietnam-10.jpg`):** Chó ta ngồi thu mình góc nghiêng có tai vểnh và thân tròn giống mèo nên bị đoán nhầm `meo` (0.70, IoU = 0.93).
   ![Lỗi dog-choxauvietnam-10](docs/errors/err_dog-choxauvietnam-10.jpg)
3. **Bỏ sót hoàn toàn (`cat-standing-toilet-daomeo-12.jpg`):** Mèo trắng đứng hai chân xuyên qua nắp hộp vệ sinh màu kem, thân bị che khuất một phần và trùng màu nền nên bị bỏ sót (FN = 1) ở ngưỡng `0.40`.
   ![Lỗi cat-standing-toilet-daomeo-12](docs/errors/err_cat-standing-toilet-daomeo-12.jpg)
4. **Gộp box khi 2 mèo nằm chồng lên nhau (`cat-friends-daomeo-15.jpg`):** Hai con mèo nằm sát và chồng thân lên nhau khiến mô hình chỉ xuất ra 1 box bao trùm phần đầu (`meo 0.41`), dẫn tới IoU với từng box ground-truth đều dưới 0.50 (2 FN, 1 FP).
   ![Lỗi cat-friends-daomeo-15](docs/errors/err_cat-friends-daomeo-15.jpg)

**Giới hạn phép đo:** Tập `test` chỉ có 16 ảnh từ ảnh mạng có nhiều góc chụp lạ/tư thế khó (mèo nằm trong hộp, chó mèo mặc đồ hoặc cuộn tròn) khác khá nhiều so với phân bố ảnh COCO `train`, nên độ lệch miền (domain shift) làm mAP50 của lớp `meo` giảm mạnh từ `0.728` (trên `val`) xuống `0.279` (trên `test`).

## 5. App
Ứng dụng đặt tại [src/app.py](src/app.py), sử dụng `models/final.pt` và ngưỡng `models/conf.txt` (`0.40`) để:
1. Vẽ bounding box phân biệt màu (`cho` xanh dương, `meo` cam) và **đếm số lượng từng loài** trên thanh trạng thái.
2. Kiểm tra tâm box so với **vùng cấm (ROI)** và phát cảnh báo khi có vật nuôi đi vào ROI.
3. Phát cảnh báo nguy cơ xung đột khi **phát hiện đồng thời cả chó và mèo** trong cùng khung hình.
4. Hỗ trợ **chống chớp cảnh báo trên video** bằng bộ đếm `N = 3` frame liên tiếp trước khi xác nhận cảnh báo.
5. Cung cấp giao diện **Web UI single-gateway** (`http://127.0.0.1:7860`, hỗ trợ kéo-thả ảnh, video và **Live Camera** trực tiếp trên trình duyệt, chỉnh ngưỡng confidence và bật/tắt ROI tức thì) cùng **CLI** xử lý hàng loạt ảnh/video hoặc webcam (`--webcam 0`).

![Demo hoạt động của app](docs/demo.gif)

## 6. Thử nghiệm thêm (tuỳ chọn)
Đã thử nghiệm quét 7 mức ngưỡng confidence (`0.15` đến `0.50`) trên cùng tập `val` (16 ảnh) bằng [scripts/tune_conf_val.py](scripts/tune_conf_val.py):
- Ngưỡng `0.15`–`0.35`: Precision = `0.8859`, Recall = `0.6389`, F1 = `0.7424`.
- Ngưỡng **`0.40`** (được chọn): Precision tăng lên `0.9375`, giữ nguyên Recall `0.6389`, đạt **F1 = `0.7599`**.
- Ngưỡng `0.50`: Recall tụt xuống `0.5764`, F1 giảm còn `0.7139`.

## 7. Hạn chế và bước tiếp
- **Hạn chế:** Tập `train` hiện chủ yếu dùng ảnh COCO (góc chụp chuẩn) nên khi gặp ảnh thực tế tại Việt Nam (chó ta, mèo nằm tư thế lạ, thiếu sáng hoặc bị che khuất) mô hình dễ nhầm giữa chó và mèo hoặc bỏ sót.
- **Nếu có thêm một tuần:** Bổ sung thêm 300–500 ảnh tự chụp/quay chó mèo tại Việt Nam vào tập `train` (kèm ảnh không có vật để giảm FP), train thêm epoch với augmentation xoay/che khuất mạnh hơn, và tích hợp thông báo qua Telegram/âm thanh khi cảnh báo ROI kích hoạt liên tục.

## 8. Cách chạy lại
Từ thư mục gốc repo, tạo môi trường Python 3.10–3.13 và cài đặt thư viện:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Chạy lại app (Web UI tại `http://127.0.0.1:7860`):

```sh
.venv/bin/python src/app.py
```

Hoặc chạy qua CLI trên thư mục ảnh / video, hoặc live camera:

```sh
.venv/bin/python src/app.py --source dataset/images/test --out docs/app_out
.venv/bin/python src/app.py --webcam 0
```

Chạy lại đánh giá trên `val` và `test` (đọc weights từ `models/final.pt`, ngưỡng từ `models/conf.txt`, dữ liệu từ `dataset/data.yaml`):

```sh
.venv/bin/python scripts/tune_conf_val.py
.venv/bin/python scripts/eval_test.py
```

Fine-tune lại mô hình từ `yolo26n.pt`:

```sh
.venv/bin/python scripts/train_yolo.py
```
