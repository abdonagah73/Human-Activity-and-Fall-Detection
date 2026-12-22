# Guardian — Human Activity & Fall Detection (Minimal Version)

This **`main`** branch contains the **minimal, standalone version** of **Guardian**: a single-file FastAPI server (`app.py`, ~145 lines), a single-file live dashboard (`index.html`), the 105-feature DSP extractor (`preprocessing.py`), the ESP32 + MPU6050 firmware (`esp32_sensor/esp32_sensor.ino`), and the 4 trained `.pkl` models (`models/`).

> Looking for the full modular architecture (`backend/` + `models/` + `training/` + `tests/`)? Switch to the **[`full-project`](../../tree/full-project)** branch.

---

## Project Contents

```text
Human-Activity-and-Fall-Detection/
├── app.py                                    # Single-file FastAPI server (COM port -> 105 DSP features -> .pkl -> Web UI)
├── preprocessing.py                          # Shared 105-feature DSP & biomechanical extractor (50 Hz, 128-sample window)
├── index.html                                # Clean single-page live Guardian dashboard
├── esp32_sensor/
│   └── esp32_sensor.ino                      # ESP32 + MPU6050 firmware (50 Hz, 21 Hz DLPF, 1s startup auto-calibration)
├── models/
│   ├── activity_model.pkl                    # SVM (RBF) — 6 daily activities (92.03% accuracy on UCI HAR)
│   ├── scaler.pkl                            # StandardScaler for activity model
│   ├── fall_model.pkl                        # XGBoost — Fall detection (99.70% Fall Recall on SisFall)
│   └── fall_scaler.pkl                       # StandardScaler for fall model
├── Human_Activity_Fall_Detection_Report.pdf  # Complete DSP Course Project Report (PDF)
└── requirements.txt                          # Python dependencies
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Flash ESP32 + MPU6050
1. Wire MPU6050 to ESP32: `3V3 -> VCC`, `GND -> GND`, `GPIO22 -> SCL`, `GPIO21 -> SDA`.
2. Open `esp32_sensor/esp32_sensor.ino` in Arduino IDE, select **ESP32 Dev Module** and your COM port, and click **Upload**.
3. Keep the sensor still for 1 second after power-up so auto-calibration zeros gyro bias and normalizes gravity to `1.00 g`.
4. Close Arduino Serial Monitor before connecting the web app.

### 3. Run the Minimal Server
```bash
python app.py
```
Open **http://127.0.0.1:8000**, leave **Auto-detect ESP32** (or select your `COM` port), and click **Connect ESP32**.

---

## Report & Documentation
- Full DSP project report included in [`Human_Activity_Fall_Detection_Report.pdf`](Human_Activity_Fall_Detection_Report.pdf).
