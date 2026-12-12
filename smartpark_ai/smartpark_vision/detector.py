import json
import os
import time
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}
LARGE_CLASSES = {"truck", "bus"}

COLOR_FREE = (0, 200, 0)
COLOR_OCCUPIED = (0, 0, 230)
COLOR_ALERT = (0, 140, 255)
COLOR_VEHICLE = (255, 160, 0)
COLOR_RESERVED = (255, 90, 0)


def rect_polygon(x1, y1, x2, y2):
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def dedupe(detections, iou_threshold=0.55):
    """Supprime les doublons inter-classes (ex. meme voiture vue 'car' et 'bus')."""
    kept = []
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        if all(box_iou(det["box"], other["box"]) < iou_threshold for other in kept):
            kept.append(det)
    return kept


class ParkingDetector:
    """Détecte les véhicules (YOLO) puis l'état de chaque place via IoU (stratégie B).

    Avec un modèle de segmentation (yolov8*-seg), l'IoU utilise le contour réel du
    véhicule ; sinon il retombe sur la boîte englobante.
    """

    def __init__(self, config_path, model_path="yolov8n-seg.pt", conf=0.35,
                 iou_threshold=0.3, double_ratio=0.35, device=None):
        with open(config_path, encoding="utf-8") as f:
            self.config = json.load(f)
        self.camera_id = self.config.get("camera_id", "cam1")
        self.slots = []
        for slot in self.config["slots"]:
            polygon = np.array(slot["polygon"], dtype=np.float32)
            self.slots.append({
                "id": slot["id"],
                "label": slot.get("label", f"S{slot['id']:02d}"),
                "type": slot.get("type", "standard"),
                "polygon": polygon,
                "area": float(cv2.contourArea(polygon)),
            })
        self.model = YOLO(model_path)
        self.model_name = os.path.splitext(os.path.basename(model_path))[0]
        self.conf = conf
        self.iou_threshold = iou_threshold
        self.double_ratio = double_ratio
        self.device = device
        self._slot_masks = None
        self._mask_shape = None

    @property
    def total_slots(self):
        return len(self.slots)

    def _init_slot_masks(self, shape):
        h, w = shape[:2]
        masks = []
        for slot in self.slots:
            pts = np.round(slot["polygon"]).astype(np.int32)
            x, y, bw, bh = cv2.boundingRect(pts)
            canvas = np.zeros((h, w), np.uint8)
            cv2.fillPoly(canvas, [pts], 255)
            cropped = canvas[y:y + bh, x:x + bw]
            masks.append({"x": x, "y": y, "mask": cropped,
                          "area": float(cv2.countNonZero(cropped))})
        self._slot_masks = masks
        self._mask_shape = (h, w)

    def detect(self, frame):
        result = self.model.predict(frame, conf=self.conf, agnostic_nms=True,
                                    verbose=False, device=self.device)[0]
        has_masks = result.masks is not None
        detections = []
        for index, box in enumerate(result.boxes):
            cls_name = result.names[int(box.cls[0])]
            if cls_name not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            detections.append({
                "box": (x1, y1, x2, y2),
                "class": cls_name,
                "confidence": round(float(box.conf[0]), 3),
                "mask": result.masks.xy[index] if has_masks else None,
            })
        return dedupe(detections)

    def _overlap(self, car_mask, car_area, slot_index):
        slot_mask = self._slot_masks[slot_index]
        h, w = slot_mask["mask"].shape
        sub = car_mask[slot_mask["y"]:slot_mask["y"] + h, slot_mask["x"]:slot_mask["x"] + w]
        inter = float(cv2.countNonZero(cv2.bitwise_and(sub, slot_mask["mask"])))
        return inter, slot_mask["area"]

    def _overlap_box(self, car_poly, car_area, slot_polygon, slot_area):
        inter, _ = cv2.intersectConvexConvex(slot_polygon, car_poly)
        return max(0.0, float(inter)), slot_area

    def analyze(self, frame):
        t0 = time.perf_counter()
        detections = self.detect(frame)
        h, w = frame.shape[:2]
        if self._slot_masks is None or self._mask_shape != (h, w):
            self._init_slot_masks(frame.shape)

        matches = {slot["id"]: None for slot in self.slots}
        alerts = []
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            car_mask = None
            if det["mask"] is not None and len(det["mask"]) >= 3:
                car_mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(car_mask, [np.round(det["mask"]).astype(np.int32)], 255)
                car_area = float(cv2.countNonZero(car_mask))
            else:
                car_poly = rect_polygon(x1, y1, x2, y2)
                car_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            overlapped = []
            for index, slot in enumerate(self.slots):
                if car_mask is not None:
                    inter, slot_area = self._overlap(car_mask, car_area, index)
                else:
                    inter, slot_area = self._overlap_box(car_poly, car_area,
                                                         slot["polygon"], slot["area"])
                if inter <= 0:
                    continue
                union = car_area + slot_area - inter
                iou = inter / union if union > 0 else 0.0
                coverage = inter / slot_area if slot_area > 0 else 0.0
                inside = inter / car_area if car_area > 0 else 0.0
                overlapped.append((slot, coverage))
                small_vehicle = det["class"] == "motorcycle" and inside >= 0.5
                if iou >= self.iou_threshold or coverage >= 0.5 or small_vehicle:
                    current = matches[slot["id"]]
                    if current is None or iou > current["iou"]:
                        matches[slot["id"]] = {
                            "iou": round(iou, 3),
                            "coverage": round(coverage, 3),
                            "vehicle_class": det["class"],
                            "confidence": det["confidence"],
                        }
            strong = [s for s, coverage in overlapped if coverage >= self.double_ratio]
            if len(strong) >= 2 and det["class"] not in LARGE_CLASSES:
                alerts.append({
                    "slot_ids": [s["id"] for s in strong],
                    "vehicle_class": det["class"],
                    "confidence": det["confidence"],
                })

        inference_ms = (time.perf_counter() - t0) * 1000

        slots_out = []
        free = 0
        for slot in self.slots:
            match = matches[slot["id"]]
            if match is None:
                free += 1
            slots_out.append({
                "id": slot["id"],
                "label": slot["label"],
                "type": slot["type"],
                "polygon": [[round(float(px), 1), round(float(py), 1)]
                            for px, py in slot["polygon"]],
                "state": "occupied" if match else "free",
                "iou": match["iou"] if match else 0.0,
                "coverage": match["coverage"] if match else 0.0,
                "vehicle_class": match["vehicle_class"] if match else None,
            })

        occupied = self.total_slots - free
        reserved_total = sum(1 for s in self.slots if s["type"] == "reserved")
        reserved_free = sum(1 for slot, out in zip(self.slots, slots_out)
                            if slot["type"] == "reserved" and out["state"] == "free")
        return {
            "camera_id": self.camera_id,
            "model": self.model_name,
            "total": self.total_slots,
            "free": free,
            "occupied": occupied,
            "reserved_total": reserved_total,
            "reserved_free": reserved_free,
            "occupancy_rate": round(occupied / self.total_slots, 3) if self.total_slots else 0.0,
            "vehicles_detected": len(detections),
            "vehicles": [
                {"box": [round(v, 1) for v in d["box"]],
                 "class": d["class"], "confidence": d["confidence"],
                 "mask": [[round(float(px), 1), round(float(py), 1)]
                          for px, py in d["mask"]] if d["mask"] is not None else None}
                for d in detections
            ],
            "double_parking": alerts,
            "inference_ms": round(inference_ms, 1),
            "slots": slots_out,
        }


class TemporalFilter:
    """Une place ne change d'état qu'après N frames consécutives identiques (§7.2)."""

    def __init__(self, min_frames=5):
        self.min_frames = min_frames
        self.history = defaultdict(lambda: deque(maxlen=min_frames))
        self.confirmed = {}

    def update(self, raw_states):
        filtered = {}
        for slot_id, raw in raw_states.items():
            history = self.history[slot_id]
            history.append(raw)
            if len(history) == self.min_frames and len(set(history)) == 1:
                self.confirmed[slot_id] = raw
            confirmed = self.confirmed.get(slot_id)
            if confirmed is None or confirmed == raw:
                filtered[slot_id] = raw
            else:
                filtered[slot_id] = "transition"
        return filtered


def apply_temporal(result, tracker):
    """Applique le filtrage temporel au résultat et recalcule les compteurs."""
    raw_states = {slot["id"]: slot["state"] for slot in result["slots"]}
    filtered = tracker.update(raw_states)
    free = 0
    for slot in result["slots"]:
        slot["raw_state"] = slot["state"]
        slot["state"] = filtered[slot["id"]]
        if slot["state"] == "free":
            free += 1
    result["free"] = free
    result["occupied"] = result["total"] - free
    result["reserved_free"] = sum(1 for slot in result["slots"]
                                  if slot["type"] == "reserved" and slot["state"] == "free")
    result["occupancy_rate"] = round(result["occupied"] / result["total"], 3) if result["total"] else 0.0
    return result


def draw_result(frame, result):
    img = frame.copy()
    alert_slots = {sid for alert in result["double_parking"] for sid in alert["slot_ids"]}

    for slot in result["slots"]:
        if slot["state"] == "transition":
            color = (180, 180, 180)
        elif slot["id"] in alert_slots:
            color = COLOR_ALERT
        elif slot["state"] == "occupied":
            color = COLOR_OCCUPIED
        elif slot["type"] == "reserved":
            color = COLOR_RESERVED
        else:
            color = COLOR_FREE
        pts = np.array(slot["polygon"], dtype=np.int32)
        cv2.polylines(img, [pts], True, color, 2)
        label = f"{slot['label']} {slot['state']}"
        if slot["type"] == "reserved":
            label += " (PMR)"
        cv2.putText(img, label, (int(pts[0][0]), int(pts[0][1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    for vehicle in result.get("vehicles", []):
        if vehicle.get("mask"):
            pts = np.round(np.array(vehicle["mask"])).astype(np.int32)
            cv2.polylines(img, [pts], True, COLOR_VEHICLE, 1)
        else:
            x1, y1, x2, y2 = (int(v) for v in vehicle["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_VEHICLE, 1)

    panel = f"Libres : {result['free']}/{result['total']}    Taux d'occupation : {result['occupancy_rate']:.0%}"
    if result.get("reserved_total"):
        panel += f"    PMR libre : {result['reserved_free']}/{result['reserved_total']}"
    (tw, th), _ = cv2.getTextSize(panel, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    cv2.rectangle(img, (10, 10), (34 + tw, 48), (30, 30, 30), -1)
    cv2.putText(img, panel, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    if result["double_parking"]:
        pairs = "  ".join("-".join(f"S{sid:02d}" for sid in a["slot_ids"])
                          for a in result["double_parking"])
        cv2.rectangle(img, (10, img.shape[0] - 52), (760, img.shape[0] - 12), (0, 0, 180), -1)
        cv2.putText(img, f"ALERTE stationnement sur 2 places : {pairs}",
                    (22, img.shape[0] - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return img
