# YOLOv11 Attendance System (High Accuracy + Report Export)

This project combines:
- **YOLO face detection** for fast face localization
- **Face embeddings** for recognition (`facenet-pytorch` by default)
- **FAISS** for fast matching
- **Temporal voting** to reduce false positives
- **CSV + XLSX attendance reports**
- **Streamlit dashboard**

## 1) Folder setup
Place your files like this:

```text
attendance_yolo11_project/
├── models/
│   └── yolo/
│       └── best.pt              # your trained face detection model
├── data/
│   ├── students/
│   │   ├── 22001_Ajay/
│   │   │   ├── 1.jpg
│   │   │   ├── 2.jpg
│   │   │   └── 3.jpg
│   │   ├── 22002_Priya/
│   │   └── ...
│   ├── input/
│   │   ├── classroom.mp4
│   │   └── image1.jpg
│   └── reports/
```

Folder names under `data/students` are parsed as:
- `student_id` = part before first `_`
- `student_name` = part after first `_`

Example: `22001_Ajay`

## 2) Install
Create and activate a virtual environment, then run:

```bash
pip install -r requirements.txt
```

If `facenet-pytorch` is hard to install on your system, first install a PyTorch version matching your Python + CUDA/CPU.

## 3) Build embeddings database
This step enrolls all students from `data/students` and stores a FAISS index.

```bash
python scripts/build_embeddings.py --config config.yaml
```

## 4) Run attendance on video or images
### For video:
```bash
python scripts/run_attendance.py --config config.yaml --source data/input/classroom.mp4 --session-id class_a_morning
```

### For a folder of images:
```bash
python scripts/run_attendance.py --config config.yaml --source data/input --session-id class_a_images
```

## 5) Run the dashboard
```bash
streamlit run app.py
```

## Accuracy tips
- Use **5 to 15 images per student** with different angles and lighting.
- Keep face detector model trained only for **face detection**, not student identity.
- Tune `matching.threshold` in `config.yaml` using your real classroom data.
- Increase `temporal_voting.required_votes` if you see false positives.
- Ensure student face crops are not blurry.

## Optional higher-accuracy embeddings
The code supports `provider: insightface` too, but that setup is more environment-sensitive on Windows. Default is `facenet` because it is easier to run.

## Notes
- This ZIP includes the **full code structure**.
- You still need to provide your own **YOLO face detector weights** at `models/yolo/best.pt`.
- Reports are saved to `data/reports/`.
