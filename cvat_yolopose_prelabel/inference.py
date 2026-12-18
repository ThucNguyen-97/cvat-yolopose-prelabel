import io
import requests
from PIL import Image

class Predictor:
    def __init__(self, mode="local", model_path=None, endpoint=None, conf=0.25, iou=0.45):
        self.mode, self.conf, self.iou = mode, conf, iou
        self.endpoint = endpoint
        self.model = None
        if mode == "local":
            from ultralytics import YOLO
            self.model = YOLO(model_path)

    def predict(self, image_bytes):
        if self.mode == "http":
            r = requests.post(self.endpoint, files={"image": ("image.jpg", image_bytes, "image/jpeg")},
                              data={"conf": self.conf, "iou": self.iou}, timeout=180)
            r.raise_for_status()
            return r.json().get("predictions", [])
        results = self.model(Image.open(io.BytesIO(image_bytes)), conf=self.conf, iou=self.iou, verbose=False)
        out = []
        for result in results:
            boxes = result.boxes.xyxy.cpu().tolist() if result.boxes is not None else []
            scores = result.boxes.conf.cpu().tolist() if result.boxes is not None else []
            kpts = result.keypoints.data.cpu().tolist() if result.keypoints is not None else []
            for box, score, points in zip(boxes, scores, kpts):
                out.append({"bbox": box, "score": score, "keypoints": points})
        return out
