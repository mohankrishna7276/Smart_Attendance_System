from __future__ import annotations

from pathlib import Path
from typing import List, Dict
import pandas as pd


def save_reports(rows: List[Dict], output_dir: str | Path, session_id: str) -> Dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=[
            'student_id', 'student_name', 'student_label', 'date', 'first_seen', 'last_seen',
            'status', 'best_confidence', 'valid_detections', 'source_name', 'snapshot_path'
        ])

    csv_path = output_dir / f'attendance_{session_id}.csv'
    xlsx_path = output_dir / f'attendance_{session_id}.xlsx'
    summary_path = output_dir / f'summary_{session_id}.csv'

    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)

    summary = {
        'session_id': session_id,
        'total_present': int(len(df)),
        'avg_confidence': float(df['best_confidence'].mean()) if not df.empty else 0.0,
    }
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    return {
        'csv': str(csv_path),
        'xlsx': str(xlsx_path),
        'summary_csv': str(summary_path),
    }
