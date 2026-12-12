import argparse
import json
import math
import os

import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}


def split_on_gaps(row):
    """Separe une rangee fusionnee en deux si un ecart est anormalement grand."""
    row = sorted(row, key=lambda p: p[0])
    if len(row) < 3:
        return [row] if len(row) >= 2 else []
    gaps = [row[k + 1][0] - row[k][0] for k in range(len(row) - 1)]
    median = float(np.median(gaps))
    parts, current = [], [row[0]]
    for gap, point in zip(gaps, row[1:]):
        if gap > 2.2 * median:
            parts.append(current)
            current = [point]
        else:
            current.append(point)
    parts.append(current)
    return [part for part in parts if len(part) >= 2]


def group_rows(centers, tol=28.0):
    """Regroupe les centres de vehicules en rangees (droites quasi horizontales)."""
    remaining = list(centers)
    rows = []
    while len(remaining) >= 2:
        best_inliers, best_line = None, None
        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                x1, y1 = remaining[i]
                x2, y2 = remaining[j]
                if abs(x2 - x1) < 40:
                    continue
                m = (y2 - y1) / (x2 - x1)
                if not -0.7 < m < 0.15:
                    continue
                b = y1 - m * x1
                inliers = [p for p in remaining if abs(p[1] - (m * p[0] + b)) < tol]
                if best_inliers is None or len(inliers) > len(best_inliers):
                    best_inliers, best_line = inliers, (m, b)
        if best_inliers is None or len(best_inliers) < 2:
            break
        rows.append(best_inliers)
        remaining = [p for p in remaining if p not in best_inliers]
    for point in remaining:
        rows.append([point])
    split_rows = []
    for row in rows:
        split_rows.extend(split_on_gaps(row))
    return split_rows


def make_quad(cx, cy, half_w, half_h, ux, uy):
    vx, vy = -uy, ux
    points = [
        (cx + half_w * ux + half_h * vx, cy + half_w * uy + half_h * vy),
        (cx + half_w * ux - half_h * vx, cy + half_w * uy - half_h * vy),
        (cx - half_w * ux - half_h * vx, cy - half_w * uy - half_h * vy),
        (cx - half_w * ux + half_h * vx, cy - half_w * uy + half_h * vy),
    ]
    return [[round(px, 1), round(py, 1)] for px, py in points]


def main():
    parser = argparse.ArgumentParser(
        description="Genere une config de places alignees sur les rangees de vehicules detectes")
    parser.add_argument("image")
    parser.add_argument("config")
    parser.add_argument("--model", default="yolov8n-seg.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--depth", type=float, default=1.35,
                        help="profondeur de la place relative a la hauteur du vehicule")
    parser.add_argument("--camera-id", default="cam1")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Image introuvable : {args.image}")
    height, width = img.shape[:2]

    result = YOLO(args.model).predict(img, conf=args.conf, agnostic_nms=True, verbose=False)[0]
    detections = []
    for box in result.boxes:
        if result.names[int(box.cls[0])] not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        detections.append({
            "center": ((x1 + x2) / 2, (y1 + y2) / 2),
            "h": y2 - y1,
        })
    if not detections:
        raise SystemExit("Aucun vehicule detecte : baisser --conf ou changer d'image")

    by_center = {d["center"]: d for d in detections}
    rows = group_rows([d["center"] for d in detections])
    rows = [row for row in rows if len(row) >= 2]
    if not rows:
        raise SystemExit("Rangees non identifiees : verifier l'image")
    rows.sort(key=lambda row: np.mean([c[1] for c in row]))

    bays = []
    for row in rows:
        row.sort(key=lambda c: c[0])
        dets = [by_center[c] for c in row]
        xs = np.array([d["center"][0] for d in dets])
        ys = np.array([d["center"][1] for d in dets])
        slope = float(np.polyfit(xs, ys, 1)[0])
        theta = math.atan(slope)
        ux, uy = math.cos(theta), math.sin(theta)
        diffs = []
        for k in range(len(dets) - 1):
            dx = dets[k + 1]["center"][0] - dets[k]["center"][0]
            diffs.append(dx / ux)
        spacing = float(np.median(diffs))
        half_h = float(np.median([d["h"] for d in dets])) / 2 * args.depth

        for k, det in enumerate(dets):
            cx, cy = det["center"]
            local = []
            if k > 0:
                local.append(diffs[k - 1])
            if k < len(diffs):
                local.append(diffs[k])
            slot_w = float(np.mean(local)) if local else spacing
            half_w = slot_w / 2 * 0.98
            bays.append(make_quad(cx, cy, half_w, half_h, ux, uy))
            if k < len(dets) - 1:
                dx = dets[k + 1]["center"][0] - cx
                missing = max(0, int(round(dx / ux / spacing)) - 1)
                for step in range(1, missing + 1):
                    odd = spacing / 2 * 0.98
                    bays.append(make_quad(cx + ux * spacing * step,
                                          cy + uy * spacing * step,
                                          odd, half_h, ux, uy))

    slots = []
    for index, polygon in enumerate(bays, start=1):
        clipped = [[min(max(px, 0.0), float(width)), min(max(py, 0.0), float(height))]
                   for px, py in polygon]
        slots.append({
            "id": index,
            "label": f"S{index:02d}",
            "type": "standard",
            "polygon": clipped,
        })

    config = {"camera_id": args.camera_id,
              "image": os.path.basename(args.image),
              "slots": slots}
    os.makedirs(os.path.dirname(args.config) or ".", exist_ok=True)
    with open(args.config, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"{len(slots)} places generees dans {args.config}")
    print("Completez les places vides avec tools/slot_picker.py")


if __name__ == "__main__":
    main()
