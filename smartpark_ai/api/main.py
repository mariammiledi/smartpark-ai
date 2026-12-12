import json
import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from smartpark_vision.detector import ParkingDetector, draw_result

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = os.environ.get("SMARTPARK_CONFIG", str(ROOT / "configs" / "cam1_slots.json"))
DB_PATH = ROOT / "data" / "history.db"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

state = {}


def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            total INTEGER NOT NULL,
            free INTEGER NOT NULL,
            occupied INTEGER NOT NULL,
            occupancy_rate REAL NOT NULL,
            double_parking INTEGER NOT NULL,
            payload TEXT NOT NULL)""")


def save_detection(result):
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO detections (camera_id, ts, total, free, occupied, "
            "occupancy_rate, double_parking, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (result["camera_id"], ts, result["total"], result["free"],
             result["occupied"], result["occupancy_rate"],
             len(result["double_parking"]), json.dumps(result, ensure_ascii=False)))
    return ts


@asynccontextmanager
async def lifespan(app):
    state["detector"] = ParkingDetector(CONFIG_PATH)
    init_db()
    yield


app = FastAPI(title="SmartPark AI - API Vision", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(RESULTS_DIR)), name="static")


@app.get("/health")
def health():
    detector = state["detector"]
    return {
        "status": "ok",
        "camera_id": detector.camera_id,
        "model": detector.model_name,
        "slots": detector.total_slots,
    }


@app.get("/parkings/{parking_id}/availability")
def availability(parking_id: str):
    last = state.get("last_status")
    if last is None:
        raise HTTPException(status_code=404, detail="Aucune detection disponible")
    return last


@app.post("/vision/frame")
async def analyze_frame(file: UploadFile = File(...)):
    data = await file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Image illisible")
    detector = state["detector"]
    result = detector.analyze(frame)
    ts = save_detection(result)
    state["last_status"] = result
    filename = f"annotated_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    cv2.imwrite(str(RESULTS_DIR / filename), draw_result(frame, result))
    return {"timestamp": ts, "status": result, "annotated_url": f"/static/{filename}"}


@app.get("/history")
def history(limit: int = 20):
    limit = max(1, min(limit, 200))
    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            "SELECT id, camera_id, ts, total, free, occupied, occupancy_rate, "
            "double_parking FROM detections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    keys = ["id", "camera_id", "ts", "total", "free", "occupied",
            "occupancy_rate", "double_parking"]
    return [dict(zip(keys, row)) for row in rows]


@app.get("/history/stats")
def history_stats():
    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            "SELECT substr(ts, 1, 10) AS day, COUNT(*), ROUND(AVG(occupancy_rate), 3), "
            "ROUND(AVG(free), 2) FROM detections GROUP BY day ORDER BY day").fetchall()
    return [{"day": r[0], "detections": r[1], "avg_occupancy_rate": r[2],
             "avg_free": r[3]} for r in rows]
