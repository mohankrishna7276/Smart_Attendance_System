from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from ultralytics import YOLO


class FaceDetector:
    def __init__(self, model_path: str | Path, conf: float = 0.45, iou: float = 0.5, device: str = 'cpu') -> None:
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou
        self.device = device

    def detect(self, image: np.ndarray, imgsz: int = 960) -> List[Dict[str, Any]]:
        results = self.model.predict(source=image, conf=self.conf, iou=self.iou, verbose=False, device=self.device, imgsz=imgsz)
        detections: List[Dict[str, Any]] = []
        if not results:
            return detections
        r = results[0]
        if r.boxes is None:
            return detections
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else np.ones((len(boxes),), dtype=np.float32)
        clss = r.boxes.cls.cpu().numpy() if r.boxes.cls is not None else np.zeros((len(boxes),), dtype=np.float32)
        for box, conf, cls_id in zip(boxes, confs, clss):
            detections.append({
                'box': box.tolist(),
                'conf': float(conf),
                'class_id': int(cls_id),
            })
        return detections
