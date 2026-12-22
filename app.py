"""Simple standalone FastAPI server: ESP32 -> 105 DSP Features -> .pkl Models -> Guardian UI."""
from __future__ import annotations

import asyncio, contextlib, math, sys, time
from collections import deque
from datetime import datetime
from pathlib import Path
import joblib, numpy as np, serial, serial.tools.list_ports, uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from preprocessing import ACTIVITY_LABELS, WINDOW_SIZE, extract_features  # noqa: E402

MODELS = BASE / "models"
act_model, act_scaler = joblib.load(MODELS / "activity_model.pkl"), joblib.load(MODELS / "scaler.pkl")
fall_model, fall_scaler = joblib.load(MODELS / "fall_model.pkl"), joblib.load(MODELS / "fall_scaler.pkl")

buffer: deque[list[float]] = deque(maxlen=WINDOW_SIZE)
history: deque[dict] = deque(maxlen=25)
state = {
    "connected": False, "port": None, "error": None, "samples": 0,
    "ax": 0.0, "ay": 0.0, "az": 0.0, "gx": 0.0, "gy": 0.0, "gz": 0.0,
    "acc_mag": 0.0, "gyro_mag": 0.0, "activity": "Waiting for ESP32",
    "confidence": 0.0, "fall_risk": 0.0, "fall_alert": False,
    "updated_at": None, "last_fall_ts": -1e9, "dismissed_until": -1e9,
}


class PortReq(BaseModel):
    port: str | None = None


def detect_esp32_port() -> str | None:
    """Prefer USB-UART bridges (CP210x/CH340/FTDI) over Bluetooth or Intel AMT ports."""
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        return None

    def score(p) -> int:
        desc = f"{p.description or ''} {p.hwid or ''}".lower()
        s = 0
        if any(k in desc for k in ("cp210", "ch340", "ch910", "ftdi", "10c4:ea60", "1a86:", "usb serial", "uart")):
            s += 100
        if "usb" in desc:
            s += 20
        if any(k in desc for k in ("bluetooth", "bthenum", "intel", "amt", "sol")):
            s -= 100
        return s

    best = max(ports, key=score)
    return str(best.device)


def serial_worker(stop_flag: list[bool]) -> None:
    ser = None
    last_log_ts, last_act = 0.0, ""
    while not stop_flag[0]:
        target = state["port"]
        if not target:
            if ser is not None:
                with contextlib.suppress(Exception): ser.close()
                ser = None
            state["connected"] = False
            time.sleep(0.15)
            continue
        try:
            if ser is None or not ser.is_open or ser.port != target:
                if ser is not None:
                    with contextlib.suppress(Exception): ser.close()
                ser = serial.Serial(target, 115200, timeout=0.4)
                state["connected"], state["error"] = True, None
            line = ser.readline().decode("utf-8", errors="replace").strip()
            parts = line.split(",")
            if len(parts) != 6:
                continue
            vals = [float(x) for x in parts]
            ax, ay, az, gx, gy, gz = vals
            state.update(
                ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz,
                acc_mag=math.sqrt(ax*ax + ay*ay + az*az),
                gyro_mag=math.sqrt(gx*gx + gy*gy + gz*gz),
                samples=state["samples"] + 1, connected=True, error=None,
            )
            buffer.append(vals)
            if len(buffer) == WINDOW_SIZE and state["samples"] % 25 == 0:
                now = time.monotonic()
                feats = extract_features(np.asarray(buffer, dtype=np.float64)).reshape(1, -1)
                probs = act_model.predict_proba(act_scaler.transform(feats))[0]
                fall_prob = float(fall_model.predict_proba(fall_scaler.transform(feats))[0][1])
                is_fall = fall_prob >= 0.5
                if is_fall and now >= state["dismissed_until"] and (now - state["last_fall_ts"]) >= 10.0:
                    state["last_fall_ts"], state["fall_alert"] = now, True
                act = "Falling" if is_fall else ACTIVITY_LABELS[int(np.argmax(probs))]
                conf = round((fall_prob if is_fall else float(np.max(probs))) * 100)
                ts_str = datetime.now().strftime("%I:%M:%S %p")
                state.update(activity=act, confidence=conf, fall_risk=round(fall_prob * 100, 1), updated_at=ts_str)
                if act != last_act or (now - last_log_ts) >= 2.0:
                    history.appendleft({"activity": act, "confidence": conf, "fall": is_fall, "time": ts_str})
                    last_log_ts, last_act = now, act
        except Exception as exc:
            state["connected"], state["error"] = False, str(exc)
            if ser is not None:
                with contextlib.suppress(Exception): ser.close()
                ser = None
            time.sleep(1.0)
    if ser is not None:
        with contextlib.suppress(Exception): ser.close()


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    stop_flag = [False]
    task = asyncio.create_task(asyncio.to_thread(serial_worker, stop_flag))
    try: yield
    finally:
        stop_flag[0] = True
        await task


app = FastAPI(title="Guardian", lifespan=lifespan)

@app.get("/")
def home():
    return FileResponse(BASE / "index.html")

@app.get("/api/ports")
def get_ports():
    return {"ports": [{"device": p.device, "desc": p.description} for p in serial.tools.list_ports.comports()]}

@app.post("/api/connect")
def connect_port(req: PortReq):
    chosen = (req.port or "").strip() or detect_esp32_port()
    if not chosen:
        raise HTTPException(status_code=400, detail="No serial COM port detected. Plug in ESP32 USB.")
    # Quick probe so user gets immediate feedback if port is busy or missing
    try:
        probe = serial.Serial(chosen, 115200, timeout=0.2)
        probe.close()
    except (serial.SerialException, OSError) as exc:
        state.update(port=None, connected=False, error=f"{chosen}: {exc}")
        raise HTTPException(status_code=400, detail=f"Cannot open {chosen}: {exc}") from exc

    buffer.clear()
    state.update(port=chosen, connected=True, samples=0, error=None, activity="Waiting for ESP32", updated_at=None)
    return {"port": chosen, "connected": True}

@app.post("/api/disconnect")
def disconnect_port():
    buffer.clear()
    state.update(port=None, connected=False, error=None, samples=0, ax=0, ay=0, az=0, gx=0, gy=0, gz=0, acc_mag=0, gyro_mag=0, activity="Waiting for ESP32", confidence=0, updated_at=None)
    return {"ok": True}

@app.post("/api/fall/acknowledge")
def ack_fall():
    state["fall_alert"] = False
    state["dismissed_until"] = time.monotonic() + 10.0
    return {"ok": True}

@app.get("/api/live")
def live():
    return {**state, "buffer": len(buffer), "history": list(history)}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
