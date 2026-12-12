"""Génère les figures explicatives de la présentation SmartPark AI."""
import json
import math
import os

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np

from smartpark_vision.detector import ParkingDetector

OUT = os.path.join("presentation", "figures")
os.makedirs(OUT, exist_ok=True)

frame = cv2.imread("data/cam1.png")
H, W = frame.shape[:2]
detector = ParkingDetector("configs/cam1_slots.json", "yolov8n-seg.pt")
dets = detector.detect(frame)
cfg = json.load(open("configs/cam1_slots.json", encoding="utf-8"))

ORANGE = (0, 150, 255)
GREEN = (60, 170, 0)
RED = (0, 0, 220)


def save(name, img):
    cv2.imwrite(os.path.join(OUT, name), img)
    print("ok", name, img.shape)


def mask_of(det):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(det["mask"]).astype(np.int32)], 255)
    return m


def hstack(panels, gap=28, bg=(255, 255, 255)):
    h = max(p.shape[0] for p in panels)
    pads = []
    for p in panels:
        pad = np.full((h, p.shape[1], 3), bg, np.uint8)
        pad[:p.shape[0]] = p
        pads.append(pad)
    total_w = sum(p.shape[1] for p in pads) + gap * (len(pads) - 1)
    out = np.full((h, total_w, 3), bg, np.uint8)
    x = 0
    for p in pads:
        out[:, x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    return out


def vstack(panels, gap=24, bg=(255, 255, 255)):
    w = max(p.shape[1] for p in panels)
    pads = []
    for p in panels:
        pad = np.full((p.shape[0], w, 3), bg, np.uint8)
        pad[:, :p.shape[1]] = p
        pads.append(pad)
    total_h = sum(p.shape[0] for p in pads) + gap * (len(pads) - 1)
    out = np.full((total_h, w, 3), bg, np.uint8)
    y = 0
    for p in pads:
        out[y:y + p.shape[0], :p.shape[1]] = p
        y += p.shape[0] + gap
    return out


# ---------- F1 : boîtes vs masques (rangée basse) ----------
CROP = (860, 360, 1290, 800)  # x1,y1,x2,y2


def crop(img):
    x1, y1, x2, y2 = CROP
    return img[y1:y2, x1:x2].copy()


def draw_boxes(img):
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), ORANGE, 3)
    return out


def draw_masks(img, alpha=0.45):
    out = img.copy()
    layer = out.copy()
    for d in dets:
        if d["mask"] is None:
            continue
        m = mask_of(d)[CROP[1]:CROP[3], CROP[0]:CROP[2]]
        layer[m > 0] = ORANGE
    cv2.addWeighted(layer, alpha, out, 1 - alpha, 0, out)
    for d in dets:
        if d["mask"] is None:
            continue
        cv2.polylines(out, [np.round(d["mask"]).astype(np.int32) - [CROP[0], CROP[1]]],
                      True, ORANGE, 3)
    return out


boxed = draw_boxes(crop(frame))
masked = draw_masks(crop(frame))
save("fig_box_vs_mask.png", hstack([boxed, masked]))

# ---------- F2 : zoom masque d'une voiture ----------
x1, y1, x2, y2 = 960, 380, 1290, 760
zoom = frame[y1:y2, x1:x2].copy()
layer = zoom.copy()
for d in dets:
    if d["mask"] is None:
        continue
    bx1, by1, bx2, by2 = d["box"]
    if not (bx1 < x2 and bx2 > x1 and by1 < y2 and by2 > y1):
        continue
    m = mask_of(d)[y1:y2, x1:x2]
    layer[m > 0] = ORANGE
cv2.addWeighted(layer, 0.4, zoom, 0.6, 0, zoom)
for d in dets:
    if d["mask"] is None:
        continue
    bx1, by1, bx2, by2 = d["box"]
    if not (bx1 < x2 and bx2 > x1 and by1 < y2 and by2 > y1):
        continue
    cv2.polylines(zoom, [np.round(d["mask"]).astype(np.int32) - [x1, y1]], True,
                  (255, 120, 0), 3)
box_old = None
for d in dets:
    bx1, by1, bx2, by2 = d["box"]
    if not (bx1 < x2 and bx2 > x1 and by1 < y2 and by2 > y1):
        continue
    cv2.rectangle(zoom, (int(bx1) - x1, int(by1) - y1), (int(bx2) - x1, int(by2) - y1),
                  (170, 170, 170), 2, cv2.LINE_AA)
save("fig_mask_zoom.png", zoom)

# ---------- F3 : schéma IoU avec géométrie réelle (S13) ----------
slot = next(s for s in cfg["slots"] if s["id"] == 13)
slot_poly = np.array(slot["polygon"], dtype=np.float32)
slot_mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(slot_mask, [np.round(slot_poly).astype(np.int32)], 255)
slot_area = float(cv2.countNonZero(slot_mask))
best, best_inter = None, 0
for d in dets:
    if d["mask"] is None:
        continue
    car_mask = mask_of(d)
    inter = float(cv2.countNonZero(cv2.bitwise_and(car_mask, slot_mask)))
    if inter > best_inter:
        best, best_inter = d, inter
car_mask = mask_of(best)
car_area = float(cv2.countNonZero(car_mask))
union = car_area + slot_area - best_inter
iou = best_inter / union
print("S13 réel: inter", best_inter, "union", union, "iou", round(iou, 3))

S = 2
mx = int(slot_poly[:, 0].min()) - 70
my = int(slot_poly[:, 1].min()) - 60
x1, y1 = max(0, mx), max(0, my)
x2 = min(W, int(slot_poly[:, 0].max()) + 130)
y2 = min(H, int(slot_poly[:, 1].max()) + 130)
w, h = x2 - x1, y2 - y1
# fond image très clair
blur = cv2.GaussianBlur(frame, (0, 0), 6)
base = blur[y1:y1 + h, x1:x1 + w]
bg = cv2.addWeighted(base, 0.10, np.full_like(base, 255), 0.90, 0)
bg = cv2.resize(bg, (w * S, h * S), interpolation=cv2.INTER_AREA)

slot_pts = (np.round(slot_poly) - [x1, y1]).astype(np.int32) * S
car_pts = (np.round(best["mask"]) - [x1, y1]).astype(np.int32) * S
car_pts[:, 0] = np.clip(car_pts[:, 0], 0, w * S - 1)
car_pts[:, 1] = np.clip(car_pts[:, 1], 0, h * S - 1)

inter_layer = bg.copy()
inter_mask = cv2.bitwise_and(car_mask, slot_mask)[y1:y1 + h, x1:x1 + w]
inter_mask = cv2.resize(inter_mask, (w * S, h * S), interpolation=cv2.INTER_NEAREST)
inter_layer[inter_mask > 0] = (235, 130, 20)
bg = cv2.addWeighted(inter_layer, 0.55, bg, 0.45, 0)

cv2.polylines(bg, [slot_pts], True, GREEN, 5, cv2.LINE_AA)
cv2.polylines(bg, [car_pts], True, ORANGE, 5, cv2.LINE_AA)

font = cv2.FONT_HERSHEY_SIMPLEX
cv2.rectangle(bg, (14, 14), (14 + 560, 14 + 126), (255, 255, 255), -1)
cv2.rectangle(bg, (14, 14), (14 + 560, 14 + 126), (220, 220, 220), 2)
cv2.putText(bg, f"Intersection = {int(best_inter):,} px".replace(",", " "), (30, 50),
            font, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
cv2.putText(bg, f"Union = {int(union):,} px".replace(",", " "), (30, 90),
            font, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
cv2.putText(bg, f"IoU = {iou:.2f}".replace(".", ","), (30, 128), font, 0.85,
            (200, 60, 0), 2, cv2.LINE_AA)

# légendes
legend_y = bg.shape[0] - 22
cv2.line(bg, (26, legend_y - 8), (66, legend_y - 8), GREEN, 6)
cv2.putText(bg, "place", (80, legend_y), font, 0.62, (30, 30, 30), 2, cv2.LINE_AA)
cv2.line(bg, (212, legend_y - 8), (252, legend_y - 8), ORANGE, 6)
cv2.putText(bg, "vehicule", (266, legend_y), font, 0.62, (30, 30, 30), 2, cv2.LINE_AA)
cv2.rectangle(bg, (424, legend_y - 19), (450, legend_y - 1), (235, 130, 20), -1)
cv2.putText(bg, "intersection", (462, legend_y), font, 0.62, (30, 30, 30), 2, cv2.LINE_AA)
save("fig_iou_schema.png", bg)

# ---------- F4 : masque binaire de la place ----------
pad = 26
sx1, sy1, sx2, sy2 = (int(v) for v in (slot_poly[:, 0].min(), slot_poly[:, 1].min(),
                                      slot_poly[:, 0].max(), slot_poly[:, 1].max()))
sx1, sy1 = max(0, sx1 - pad), max(0, sy1 - pad)
sx2, sy2 = min(W, sx2 + pad), min(H, sy2 + pad)
left = frame[sy1:sy2, sx1:sx2].copy()
cv2.polylines(left, [np.round(slot_poly).astype(np.int32) - [sx1, sy1]], True, GREEN, 4)
binimg = np.zeros_like(frame)
binimg[slot_mask > 0] = (255, 255, 255)
right = binimg[sy1:sy2, sx1:sx2].copy()
cv2.rectangle(right, (pad, pad), (right.shape[1] - pad, right.shape[0] - pad),
              (90, 90, 90), 2)
cv2.putText(right, f"{int(slot_area)} px", (pad + 8, pad + 30), font, 0.8,
            (90, 90, 90), 2, cv2.LINE_AA)
save("fig_slot_bitmap.png", hstack([left, right]))

# ---------- F5 : croisement en 3 étapes (S13) ----------
x1, y1 = sx1, sy1
w, h = sx2 - sx1, sy2 - sy1
p1 = np.zeros((h, w, 3), np.uint8)
p1[car_mask[y1:y1 + h, x1:x1 + w] > 0] = (0, 150, 255)
p2 = np.zeros((h, w, 3), np.uint8)
p2[slot_mask[y1:y1 + h, x1:x1 + w] > 0] = (60, 170, 0)
p3 = (frame[y1:y1 + h, x1:x1 + w] * 0.45 + 130).astype(np.uint8)
and_mask = cv2.bitwise_and(car_mask, slot_mask)[y1:y1 + h, x1:x1 + w]
p3[and_mask > 0] = (235, 130, 20)
cv2.putText(p3, f"{int(best_inter)} px", (12, 34), font, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
save("fig_overlap_steps.png", hstack([p1, p2, p3]))

# ---------- F6 : places générées automatiquement (réplique auto_slots) ----------
import sys
sys.path.insert(0, ".")
from tools.auto_slots import group_rows, make_quad

centers = []
for d in dets:
    bx1, by1, bx2, by2 = d["box"]
    centers.append({"center": ((bx1 + bx2) / 2, (by1 + by2) / 2), "h": by2 - by1})
by_center = {d["center"]: d for d in centers}
rows = [r for r in group_rows([d["center"] for d in centers]) if len(r) >= 2]
rows.sort(key=lambda row: np.mean([c[1] for c in row]))
auto = []
for row in rows:
    row.sort(key=lambda c: c[0])
    ds = [by_center[c] for c in row]
    xs = np.array([d["center"][0] for d in ds])
    ys = np.array([d["center"][1] for d in ds])
    slope = float(np.polyfit(xs, ys, 1)[0])
    theta = math.atan(slope)
    ux, uy = math.cos(theta), math.sin(theta)
    diffs = []
    for k in range(len(ds) - 1):
        dx = ds[k + 1]["center"][0] - ds[k]["center"][0]
        diffs.append(dx / ux)
    spacing = float(np.median(diffs))
    half_h = float(np.median([d["h"] for d in ds])) / 2 * 1.35
    for k, det in enumerate(ds):
        cx, cy = det["center"]
        local = []
        if k > 0:
            local.append(diffs[k - 1])
        if k < len(diffs):
            local.append(diffs[k])
        slot_w = float(np.mean(local)) if local else spacing
        auto.append(make_quad(cx, cy, slot_w / 2 * 0.98, half_h, ux, uy))
        if k < len(ds) - 1:
            dx = ds[k + 1]["center"][0] - cx
            missing = max(0, int(round(dx / ux / spacing)) - 1)
            for step in range(1, missing + 1):
                auto.append(make_quad(cx + ux * spacing * step, cy + uy * spacing * step,
                                      spacing / 2 * 0.98, half_h, ux, uy))
view = frame.copy()
layer = view.copy()
for poly in auto:
    cv2.fillPoly(layer, [np.round(poly).astype(np.int32)], (255, 200, 80))
cv2.addWeighted(layer, 0.30, view, 0.70, 0, view)
for poly in auto:
    cv2.polylines(view, [np.round(poly).astype(np.int32)], True, (200, 120, 0), 2)
for d in centers:
    cv2.circle(view, (int(d["center"][0]), int(d["center"][1])), 6, (0, 160, 255), -1)
save("fig_auto_slots.png", view)
print("auto slots:", len(auto))

# ---------- F7 : vue de l'éditeur slot_picker ----------
view = frame.copy()
for s in cfg["slots"]:
    pts = np.array(s["polygon"], dtype=np.int32)
    cv2.polylines(view, [pts], True, (255, 0, 255), 2)
    cv2.putText(view, s["label"], tuple(pts[0]), font, 0.5, (255, 0, 255), 2, cv2.LINE_AA)
banner = f"{len(cfg['slots'])} places | clic gauche : ajouter | clic droit : supprimer | q : quitter"
cv2.putText(view, banner, (10, view.shape[0] - 14), font, 0.62, (255, 255, 255), 3, cv2.LINE_AA)
cv2.putText(view, banner, (10, view.shape[0] - 14), font, 0.62, (40, 40, 40), 1, cv2.LINE_AA)
save("fig_picker_view.png", view)

# ---------- F8 : zoom scénario double S16-S17 ----------
dbl = cv2.imread("results/cam1_double_annotated.jpg")
z = dbl[370:780, 840:1240].copy()
save("fig_double_zoom.png", z)

print("termine")
