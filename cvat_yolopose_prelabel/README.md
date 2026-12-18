# CVAT offline YOLOv8-Pose prelabel bridge

Bridge chạy ngoài CVAT, dùng CVAT Python SDK để đọc ảnh và ghi prelabel. Inference có 2 chế độ:

- `local`: chạy `ultralytics` với checkpoint YOLOv8-Pose trên máy bridge.
- `http`: gửi ảnh tới endpoint inference (ví dụ Colab) và nhận JSON keypoints.

## Cài đặt

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu chạy inference local, cài thêm `pip install ultralytics torch` hoặc dùng `requirements-colab.txt` cho máy GPU/Colab.

## Chạy

```powershell
$env:CVAT_URL = "http://localhost:8080"
$env:CVAT_USER = "admin"
$env:CVAT_PASSWORD = "admin"
$env:YOLO_MODE = "local"
$env:YOLO_MODEL = "weights/best.pt"
python -m cvat_yolopose_prelabel.cli --task-id 12 --label-person person --clear-existing
```

Với Colab:

```powershell
$env:YOLO_MODE = "http"
$env:YOLO_ENDPOINT = "https://<your-tunnel>/predict"
python -m cvat_yolopose_prelabel.cli --task-id 12 --label-person person
```

Hoặc chạy bằng Docker (phù hợp máy Windows chưa có Python):

```powershell
Copy-Item .env.example .env
docker compose build
$env:TASK_ID=12
docker compose run --rm prelabel
```

Trong Colab, copy `colab_server.py`, đặt `best.pt`, cài `pip install -r requirements-colab.txt`, rồi chạy `python colab_server.py`. Dùng tunnel hợp lệ để bridge truy cập được `/predict`.

Task CVAT phải có một label dạng `Skeleton`, ví dụ `person`, với 17 sublabel theo đúng thứ tự COCO: nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle.

`YOLO_ENDPOINT` nhận `multipart/form-data` với trường `image`, trả về:

```json
{"predictions":[{"bbox":[x1,y1,x2,y2],"score":0.91,
"keypoints":[[x,y,visibility], ...]}]}
```

## Quy ước pose

Mặc định dùng 17 keypoint COCO của YOLOv8-Pose. Tên keypoint và skeleton được cấu hình trong `config.py` và có thể đổi cho bộ dữ liệu cabin xe. CVAT label phải là skeleton label với số lượng sublabel tương ứng.

## Lưu ý Colab

Colab phải nhìn thấy endpoint từ máy CVAT/bridge; dùng tunnel được cấp phép trong môi trường của bạn. Không commit token hoặc mật khẩu vào mã nguồn. Nếu CVAT hoàn toàn cô lập mạng, chạy chế độ `local` hoặc chép checkpoint vào máy bridge.
