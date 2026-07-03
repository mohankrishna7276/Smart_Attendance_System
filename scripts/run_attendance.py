from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

from src.attendance_manager import AttendanceManager
from src.config import load_config
from src.detector import FaceDetector
from src.embedder import FaceEmbedder
from src.matcher import FaceMatcher
from src.quality import evaluate_face_quality
from src.reporting import save_reports
from src.utils import (
    resolve_path,
    safe_imread,
    crop_with_margin,
    list_media_files,
    is_image_file,
    is_video_file,
    ensure_dir,
    draw_box_label,
)


def process_frame(frame, detector, embedder, matcher, manager, cfg, timestamp: datetime, source_name: str, snapshot_dir: Path):
    det_cfg = cfg['detection']
    detections = detector.detect(frame, imgsz=det_cfg.get('input_size', 960))
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = map(int, det['box'])
        if min(x2 - x1, y2 - y1) < det_cfg.get('min_face_size', 64):
            continue
        face_crop, adj_box = crop_with_margin(frame, det['box'], margin=cfg['embedding'].get('facenet', {}).get('margin', 10))
        ok, stats = evaluate_face_quality(
            face_crop,
            cfg['quality']['min_brightness'],
            cfg['quality']['max_brightness'],
            cfg['quality']['min_sharpness'],
        )
        if not ok:
            draw_box_label(annotated, adj_box, 'LowQuality', color=(0, 0, 255))
            continue

        emb = embedder.get_embedding(face_crop)
        if emb is None:
            draw_box_label(annotated, adj_box, 'EmbedFail', color=(0, 0, 255))
            continue

        result = matcher.search(emb, top_k=cfg['matching'].get('top_k', 3))
        if not result.get('accepted', False):
            draw_box_label(annotated, adj_box, 'Unknown', color=(0, 165, 255))
            continue

        best = result['best_match']
        snapshot_path = ''
        if cfg['report'].get('save_snapshots', True):
            snapshot_name = f"{best['student_label']}_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            snapshot_path = str(snapshot_dir / snapshot_name)
            cv2.imwrite(snapshot_path, face_crop)

        marked, entry = manager.register_vote(
            label_info=best,
            timestamp=timestamp,
            distance=best['distance'],
            source_name=source_name,
            snapshot_path=snapshot_path,
        )
        conf_txt = f"{best['student_name']} {1.0 - best['distance']:.2f}"
        draw_box_label(annotated, adj_box, conf_txt, color=(0, 255, 0))

    return annotated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--source', required=True, help='Video file, image file, or folder path')
    parser.add_argument('--session-id', default=f'session_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    parser.add_argument('--show', action='store_true', help='Display annotated frames while processing')
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_root = cfg['_project_root']

    device = cfg['device']
    if device == 'auto':
        device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'

    detector = FaceDetector(
        model_path=resolve_path(project_root, cfg['detection']['model_path']),
        conf=cfg['detection']['conf'],
        iou=cfg['detection']['iou'],
        device=device,
    )
    embedder = FaceEmbedder(
        provider=cfg['embedding']['provider'],
        device=device,
        insightface_model_name=cfg['embedding'].get('insightface', {}).get('model_name', 'buffalo_m'),
    )
    matcher = FaceMatcher(
        index_path=resolve_path(project_root, 'embeddings_db/faiss.index'),
        labels_path=resolve_path(project_root, 'embeddings_db/labels.pkl'),
        threshold=cfg['matching']['threshold'],
    )
    manager = AttendanceManager(
        required_votes=cfg['temporal_voting']['required_votes'],
        vote_window_seconds=cfg['temporal_voting']['vote_window_seconds'],
        cooldown_seconds=cfg['temporal_voting']['cooldown_seconds'],
    )

    snapshot_dir = ensure_dir(resolve_path(project_root, 'snapshots'))
    sample_every_n = max(1, int(cfg['temporal_voting'].get('sample_every_n_frames', 3)))

    media_files = list_media_files(args.source)
    if not media_files:
        raise FileNotFoundError(f'No supported media files found at: {args.source}')

    for media_path in media_files:
        source_name = media_path.name
        if is_image_file(media_path):
            frame = safe_imread(media_path)
            if frame is None:
                continue
            annotated = process_frame(frame, detector, embedder, matcher, manager, cfg, datetime.now(), source_name, snapshot_dir)
            out_path = resolve_path(project_root, f'data/reports/annotated_{media_path.stem}.jpg')
            cv2.imwrite(str(out_path), annotated)
            if args.show:
                cv2.imshow('Attendance', annotated)
                cv2.waitKey(0)
        elif is_video_file(media_path):
            cap = cv2.VideoCapture(str(media_path))
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % sample_every_n != 0:
                    continue
                annotated = process_frame(frame, detector, embedder, matcher, manager, cfg, datetime.now(), source_name, snapshot_dir)
                if args.show:
                    cv2.imshow('Attendance', annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            cap.release()

    if args.show:
        cv2.destroyAllWindows()

    report_paths = save_reports(manager.to_rows(), resolve_path(project_root, cfg['report']['output_dir']), args.session_id)
    print('Attendance processing complete.')
    for k, v in report_paths.items():
        print(f'{k}: {v}')


if __name__ == '__main__':
    main()
