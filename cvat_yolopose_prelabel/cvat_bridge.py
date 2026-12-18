import cvat_sdk
from cvat_sdk import models
from cvat_sdk.core.proxies.annotations import AnnotationUpdateAction

class CVATBridge:
    def __init__(self, url, user, password, predictor, label_person="person", clear_existing=False):
        self.url, self.user, self.password = url, user, password
        self.predictor, self.label_person, self.clear_existing = predictor, label_person, clear_existing

    def run(self, task_id):
        configuration = cvat_sdk.make_client(self.url, credentials=(self.user, self.password))
        with configuration as client:
            task = client.tasks.retrieve(task_id)
            labels = task.get_labels()
            label = next((x for x in labels if x.name == self.label_person), None)
            if label is None:
                raise ValueError(f"Không tìm thấy label '{self.label_person}' trong task")
            elements = getattr(label, "sublabels", None) or getattr(label, "elements", None) or []
            if not elements:
                raise ValueError(f"Label '{self.label_person}' phải là skeleton label có sublabels")
            if self.clear_existing:
                task.remove_annotations()
            annotations = []
            frame_info = task.get_frames_info()
            for frame_id, info in enumerate(frame_info):
                frame = getattr(info, "frame", frame_id)
                image = task.get_frame(frame, quality="original").read()
                for pred in self.predictor.predict(image):
                    x1, y1, x2, y2 = pred["bbox"]
                    points = pred.get("keypoints", [])
                    if len(points) != len(elements):
                        raise ValueError(f"Model trả {len(points)} keypoint nhưng CVAT label có {len(elements)} sublabel")
                    sub_shapes = []
                    for element, point in zip(elements, points):
                        x, y = point[:2]
                        visibility = point[2] if len(point) > 2 else 1
                        sub_shapes.append(models.SubLabeledShapeRequest(
                            type="points", label_id=element.id, points=[x, y],
                            occluded=visibility <= 0, outside=visibility <= 0, z_order=0,
                        ))
                    annotations.append(models.LabeledShapeRequest(
                        type="skeleton", frame=frame, label_id=label.id,
                        points=[x1, y1, x2, y2], elements=sub_shapes,
                        score=pred.get("score", 1.0),
                        occluded=False, outside=False, z_order=0,
                    ))
            if annotations:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=annotations),
                                        action=AnnotationUpdateAction.CREATE)
            return len(annotations)
