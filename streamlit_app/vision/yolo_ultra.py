import os
from typing import List, Tuple, Optional


class UltralyticsYOLO:
    """Thin wrapper around ultralytics.YOLO for detection.

    Falls back to no-op if ultralytics/torch are unavailable.
    """

    def __init__(self, model_path: Optional[str] = None, conf: float = 0.3):
        self.conf = conf
        self.model = None
        try:
            from ultralytics import YOLO  # type: ignore

            if model_path and os.path.exists(model_path):
                self.model = YOLO(model_path)
            else:
                # auto-download a small model
                self.model = YOLO("yolov8n.pt")
        except Exception:
            self.model = None

        # COCO label map subset we care about
        self.coco_names = None
        try:
            if self.model and hasattr(self.model, "names"):
                self.coco_names = self.model.names
        except Exception:
            self.coco_names = None

    def detect(self, frame) -> List[dict]:
        """Return list of {label:str, conf:float, box:(x1,y1,x2,y2)} in image coords."""
        if self.model is None:
            return []
        try:
            res = self.model.predict(source=frame, conf=self.conf, verbose=False)
        except Exception:
            return []
        out: List[dict] = []
        try:
            for r in res:
                boxes = r.boxes
                if boxes is None:
                    continue
                for b in boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    conf = float(b.conf.item())
                    cls_id = int(b.cls.item())
                    label = str(cls_id)
                    if self.coco_names and cls_id in self.coco_names:
                        label = self.coco_names[cls_id]
                    out.append({"label": label, "conf": conf, "box": (x1, y1, x2, y2)})
        except Exception:
            return []
        return out


