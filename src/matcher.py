from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Any, Optional
import pickle
import numpy as np
import faiss

from .utils import l2_normalize


class FaceMatcher:
    def __init__(self, index_path: str | Path, labels_path: str | Path, threshold: float = 0.4) -> None:
        self.index_path = str(index_path)
        self.labels_path = str(labels_path)
        self.threshold = threshold
        self.index = faiss.read_index(self.index_path)
        with open(self.labels_path, 'rb') as f:
            self.labels: List[Dict[str, Any]] = pickle.load(f)

    def search(self, embedding: np.ndarray, top_k: int = 3) -> Dict[str, Any]:
        emb = l2_normalize(embedding.astype(np.float32)).reshape(1, -1)
        scores, indices = self.index.search(emb, top_k)
        matches = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.labels):
                continue
            distance = float(1.0 - score)
            entry = dict(self.labels[idx])
            entry['score'] = float(score)
            entry['distance'] = distance
            entry['accepted'] = distance <= self.threshold
            matches.append(entry)

        if not matches:
            return {'identity': 'Unknown', 'accepted': False, 'matches': []}

        best = matches[0]
        identity = best['student_label'] if best['accepted'] else 'Unknown'
        return {
            'identity': identity,
            'accepted': best['accepted'],
            'best_match': best,
            'matches': matches,
        }


def build_faiss_index(embeddings: np.ndarray):
    embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index
