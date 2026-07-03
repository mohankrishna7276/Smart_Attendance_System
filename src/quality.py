from __future__ import annotations

import cv2
import numpy as np
from typing import Dict, Tuple


def brightness_score(face_bgr) -> float:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def sharpness_score(face_bgr) -> float:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def evaluate_face_quality(face_bgr, min_brightness: float, max_brightness: float, min_sharpness: float) -> Tuple[bool, Dict[str, float]]:
    b = brightness_score(face_bgr)
    s = sharpness_score(face_bgr)
    ok = min_brightness <= b <= max_brightness and s >= min_sharpness
    return ok, {'brightness': b, 'sharpness': s}
