from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_ROOT / 'data' / 'reports'

st.set_page_config(page_title='Attendance Dashboard', layout='wide')
st.title('YOLOv11 Attendance Report Dashboard')

if not REPORT_DIR.exists():
    st.warning('No reports directory found yet. Run attendance first.')
    st.stop()

csv_files = sorted(REPORT_DIR.glob('attendance_*.csv'), reverse=True)
if not csv_files:
    st.info('No attendance CSV files found yet.')
    st.stop()

selected = st.selectbox('Select report', csv_files, format_func=lambda p: p.name)
df = pd.read_csv(selected)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric('Present Students', int(len(df)))
with col2:
    avg_conf = float(df['best_confidence'].mean()) if not df.empty and 'best_confidence' in df.columns else 0.0
    st.metric('Average Confidence', f'{avg_conf:.2f}')
with col3:
    st.metric('Unique Sources', int(df['source_name'].nunique()) if not df.empty and 'source_name' in df.columns else 0)

search = st.text_input('Search by student name or ID')
filtered = df.copy()
if search:
    search = search.strip().lower()
    filtered = filtered[
        filtered['student_name'].astype(str).str.lower().str.contains(search, na=False)
        | filtered['student_id'].astype(str).str.lower().str.contains(search, na=False)
    ]

st.dataframe(filtered, use_container_width=True)

st.download_button('Download current CSV', data=selected.read_bytes(), file_name=selected.name, mime='text/csv')

xlsx_path = selected.with_suffix('.xlsx')
if xlsx_path.exists():
    st.download_button('Download XLSX', data=xlsx_path.read_bytes(), file_name=xlsx_path.name, mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

st.subheader('Confidence distribution')
if not filtered.empty and 'best_confidence' in filtered.columns:
    st.bar_chart(filtered.set_index('student_label')['best_confidence'])
else:
    st.info('No confidence values available.')
