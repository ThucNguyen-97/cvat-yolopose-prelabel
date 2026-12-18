"""Inference endpoint for Colab.

Run after installing: pip install ultralytics flask pillow
Expose port 8000 with the tunnel mechanism approved by your environment.
"""
import os
from io import BytesIO
from flask import Flask, jsonify, request
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)
MODEL = YOLO(os.getenv("YOLO_MODEL", "best.pt"))

@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify(error="missing image"), 400
    image = Image.open(BytesIO(request.files["image"].read()))
    conf = float(request.form.get("conf", 0.25))
    iou = float(request.form.get("iou", 0.45))
    result = MODEL(image, conf=conf, iou=iou, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().tolist() if result.boxes is not None else []
    scores = result.boxes.conf.cpu().tolist() if result.boxes is not None else []
    keypoints = result.keypoints.data.cpu().tolist() if result.keypoints is not None else []
    return jsonify(predictions=[{"bbox": b, "score": s, "keypoints": k}
                                for b, s, k in zip(boxes, scores, keypoints)])

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
