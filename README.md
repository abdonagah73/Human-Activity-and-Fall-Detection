# Guardian — Human Activity & Fall Detection (Full Project Architecture)

This **`full-project`** branch contains the **complete modular architecture** organized around the two core directories **`backend/`** (FastAPI server, PySerial streaming, SQLite WAL history, WebSocket) and **`models/`** (trained `.pkl` models, evaluation reports, confusion matrices), together with `frontend/`, `hardware/`, `training/`, `docs/`, and `tests/`.

> Looking for the lightweight 1-file standalone version? Switch to the **[`main`](../../tree/main)** branch.

---

## Repository Structure (`backend/` & `models/` + Supporting Modules)

```text
Human-Activity-and-Fall-Detection/
├── backend/                                  # Full modular FastAPI backend
│   ├── main.py                               # REST APIs, WebSocket /ws, non-blocking 50 Hz loop
│   ├── sensor.py                             # PySerial USB reader, CSV parser & live counters
│   ├── preprocessing.py                      # Shared 105-feature DSP & biomechanical extractor
│   ├── prediction.py                         # Sliding-window inference & 10s fall alert debouncing
│   └── database.py                           # SQLite (WAL mode) prediction history logger
├── models/                                   # Saved ML models & evaluation reports
│   ├── activity_model.pkl                    # SVM (RBF) — 92.03% Accuracy, 0.9200 Macro-F1 (UCI HAR)
│   ├── scaler.pkl                            # Activity StandardScaler
│   ├── preprocessing.pkl                     # Feature & label metadata
│   ├── fall_model.pkl                        # XGBoost — 99.93% Acc, 99.70% Fall Recall, FN=4, FP=0 (SisFall)
│   ├── fall_scaler.pkl                       # Fall StandardScaler
│   ├── model_summary.json                    # Metrics summary served by GET /api/models
│   └── reports/                              # Classification reports, JSONs & confusion matrix PNGs
├── frontend/                                 # Clinical telemetry web dashboard (HTML/CSS/JS)
├── hardware/esp32_sensor/esp32_sensor.ino    # ESP32 + MPU6050 firmware (50 Hz, DLPF 21 Hz, auto-calibration)
├── training/                                 # Step-by-step UCI HAR & SisFall training scripts & notebooks
├── docs/                                     # Architecture & wiring diagrams + Arabic study guides
├── tests/test_pipeline.py                    # Unit & FastAPI/WebSocket integration tests
├── Human_Activity_Fall_Detection_Report.pdf  # Complete DSP Course Project Report (PDF)
└── requirements.txt
```

---

## Running the Full Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend & Dashboard
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000**, open **Hardware & Models**, select your ESP32 COM port, and click **Connect ESP32**.

### 3. (Optional) Re-download Datasets, Re-train Models, or Run Tests
```bash
python training/download_datasets.py
python training/1_activity_recognition/train_activity.py
python training/2_fall_detection/train_fall.py
python -m pytest -v tests/test_pipeline.py
```

---

## Report
- Complete DSP project report included in [`Human_Activity_Fall_Detection_Report.pdf`](Human_Activity_Fall_Detection_Report.pdf).
