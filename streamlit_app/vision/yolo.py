import os
from typing import List, Tuple, Optional

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None


class YOLODetector:
    """Minimal, optional YOLO wrapper. For demo only.

    Usage: Instantiate with path to a model (ONNX / .pt via OpenCV DNN). If cv2 is not
    installed, the detector will be a no-op.
    """

    def __init__(self, model_path: Optional[str] = None, input_size: Tuple[int, int] = (640, 640), conf_thres: float = 0.3):
        self.model_path = model_path
        self.input_size = input_size
        self.conf_thres = conf_thres
        self.net = None
        if cv2 is None:
            return
        if model_path and os.path.exists(model_path):
            try:
                self.net = cv2.dnn.readNet(model_path)
            except Exception:
                self.net = None

    def detect(self, frame) -> List[dict]:
        """Return list of detections in format: {label:str, conf:float, box:(x1,y1,x2,y2)}."""
        if cv2 is None or self.net is None:
            return []
        h0, w0 = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, self.input_size, swapRB=True, crop=False)
        self.net.setInput(blob)
        try:
            preds = self.net.forward()
        except Exception:
            return []
        # The output parsing depends on model; for many ONNX exports preds shape may vary.
        # For this demo we'll try to parse a common YOLOv5/YOLOv8 raw output: N x 85
        out = []
        if preds is None:
            return out
        arr = preds
        if isinstance(preds, list) and len(preds) > 0:
            arr = preds[0]
        try:
            flat = arr.reshape(-1, arr.shape[-1])
        except Exception:
            return out
        for row in flat:
            conf = float(row[4])
            if conf < self.conf_thres:
                continue
            # class scores follow
            cls_scores = row[5:]
            cls_id = int(cls_scores.argmax())
            score = float(cls_scores[cls_id]) * conf
            if score < self.conf_thres:
                continue
            cx, cy, w, h = map(float, row[0:4])
            # scale box to frame
            x1 = int((cx - w / 2) * w0)
            y1 = int((cy - h / 2) * h0)
            x2 = int((cx + w / 2) * w0)
            y2 = int((cy + h / 2) * h0)
            out.append({"label": str(cls_id), "conf": score, "box": (x1, y1, x2, y2)})
        return out
