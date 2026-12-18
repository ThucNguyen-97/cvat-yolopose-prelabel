import argparse
from .config import env
from .inference import Predictor
from .cvat_bridge import CVATBridge

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--label-person", default=env("CVAT_LABEL", "person"))
    p.add_argument("--clear-existing", action="store_true")
    a = p.parse_args()
    predictor = Predictor(env("YOLO_MODE", "local"), env("YOLO_MODEL", "weights/best.pt"),
                          env("YOLO_ENDPOINT"), float(env("YOLO_CONF", "0.25")), float(env("YOLO_IOU", "0.45")))
    count = CVATBridge(env("CVAT_URL", "http://localhost:8080"), env("CVAT_USER", "admin"),
                       env("CVAT_PASSWORD", "admin"), predictor, a.label_person, a.clear_existing).run(a.task_id)
    print(f"Đã tạo {count} skeleton prelabel cho task {a.task_id}")

if __name__ == "__main__":
    main()
