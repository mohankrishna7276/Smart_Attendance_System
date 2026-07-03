from __future__ import annotations

from typing import Optional
import cv2
import numpy as np
import torch
from PIL import Image

from .utils import l2_normalize


class FaceEmbedder:
    def __init__(self, provider: str = 'facenet', device: str = 'cpu', insightface_model_name: str = 'buffalo_m') -> None:
        self.provider = provider.lower()
        self.device = device
        self.model = None
        self.app = None
        self._init_model(insightface_model_name)

    def _init_model(self, insightface_model_name: str) -> None:
        if self.provider == 'facenet':
            from facenet_pytorch import InceptionResnetV1
            self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        elif self.provider == 'insightface':
            import insightface
            providers = ['CPUExecutionProvider'] if self.device == 'cpu' else None
            self.app = insightface.app.FaceAnalysis(name=insightface_model_name, providers=providers)
            self.app.prepare(ctx_id=0 if self.device != 'cpu' else -1)
        else:
            raise ValueError(f'Unsupported embedding provider: {self.provider}')

    def _preprocess_facenet(self, face_bgr: np.ndarray) -> torch.Tensor:
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_rgb = cv2.resize(face_rgb, (160, 160))
        face = Image.fromarray(face_rgb)
        arr = np.asarray(face).astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        arr = np.transpose(arr, (2, 0, 1))
        tensor = torch.from_numpy(arr).unsqueeze(0)
        return tensor.to(self.device)

    def get_embedding(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        if face_bgr is None or face_bgr.size == 0:
            return None

        if self.provider == 'facenet':
            with torch.no_grad():
                tensor = self._preprocess_facenet(face_bgr)
                emb = self.model(tensor).cpu().numpy()[0].astype(np.float32)
                return l2_normalize(emb)

        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        faces = self.app.get(face_rgb)
        if not faces:
            return None
        emb = faces[0].embedding.astype(np.float32)
        return l2_normalize(emb)
