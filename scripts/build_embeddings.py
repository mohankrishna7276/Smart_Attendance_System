from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import List, Dict

import cv2
import numpy as np
from tqdm import tqdm

from src.config import load_config
from src.detector import FaceDetector
from src.embedder import FaceEmbedder
from src.matcher import build_faiss_index
from src.quality import evaluate_face_quality
from src.utils import resolve_path, safe_imread, crop_with_margin, ensure_dir


def parse_student_folder(folder_name: str):
    parts = folder_name.split('_', 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return folder_name, folder_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = cfg['_project_root']

    device = cfg['device']
    if device == 'auto':
        device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'

    detector_cfg = cfg['detection']
    detector = FaceDetector(
        model_path=resolve_path(project_root, detector_cfg['model_path']),
        conf=detector_cfg['conf'],
        iou=detector_cfg['iou'],
        device=device,
    )

    embedder_cfg = cfg['embedding']
    embedder = FaceEmbedder(
        provider=embedder_cfg['provider'],
        device=device,
        insightface_model_name=embedder_cfg.get('insightface', {}).get('model_name', 'buffalo_m'),
    )

    students_dir = resolve_path(project_root, 'data/students')
    db_dir = ensure_dir(resolve_path(project_root, 'embeddings_db'))

    all_embeddings: List[np.ndarray] = []
    all_labels: List[Dict] = []

    student_folders = [p for p in students_dir.iterdir() if p.is_dir()]
    if not student_folders:
        raise FileNotFoundError(f'No student folders found in {students_dir}')

    for student_dir in tqdm(student_folders, desc='Enrolling students'):
        student_id, student_name = parse_student_folder(student_dir.name)
        image_files = [p for p in student_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
        for img_path in image_files:
            image = safe_imread(img_path)
            if image is None:
                continue
            detections = detector.detect(image, imgsz=detector_cfg.get('input_size', 960))
            if not detections:
                continue
            detections = sorted(detections, key=lambda d: (d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1]), reverse=True)
            face_crop, _ = crop_with_margin(image, detections[0]['box'], margin=embedder_cfg.get('facenet', {}).get('margin', 10))
            if min(face_crop.shape[:2]) < detector_cfg.get('min_face_size', 64):
                continue
            ok, stats = evaluate_face_quality(
                face_crop,
                cfg['quality']['min_brightness'],
                cfg['quality']['max_brightness'],
                cfg['quality']['min_sharpness'],
            )
            if not ok:
                continue
            emb = embedder.get_embedding(face_crop)
            if emb is None:
                continue
            all_embeddings.append(emb)
            all_labels.append({
                'student_id': student_id,
                'student_name': student_name,
                'student_label': f'{student_id}_{student_name}',
                'image_path': str(img_path),
                'brightness': stats['brightness'],
                'sharpness': stats['sharpness'],
            })

    if not all_embeddings:
        raise RuntimeError('No valid embeddings were generated. Check detector model, student images, and quality thresholds.')

    embeddings = np.vstack(all_embeddings).astype(np.float32)
    index = build_faiss_index(embeddings)
    import faiss
    faiss.write_index(index, str(db_dir / 'faiss.index'))
    with open(db_dir / 'labels.pkl', 'wb') as f:
        pickle.dump(all_labels, f)

    print(f'Embeddings built successfully: {len(all_embeddings)} samples')
    print(f'FAISS index saved to: {db_dir / "faiss.index"}')
    print(f'Labels saved to: {db_dir / "labels.pkl"}')


if __name__ == '__main__':
    main()
