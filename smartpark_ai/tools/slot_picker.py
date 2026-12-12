import argparse
import json
import os

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Definit les places de parking (config JSON)")
    parser.add_argument("image", help="image de reference de la camera")
    parser.add_argument("config", help="fichier JSON a creer ou modifier")
    parser.add_argument("--width", type=int, default=90, help="largeur d'une place (px)")
    parser.add_argument("--height", type=int, default=45, help="hauteur d'une place (px)")
    parser.add_argument("--camera-id", default="cam1")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Image introuvable : {args.image}")

    if os.path.exists(args.config):
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = {"camera_id": args.camera_id,
                  "image": os.path.basename(args.image),
                  "slots": []}

    def save():
        for index, slot in enumerate(config["slots"], start=1):
            slot["id"] = index
            slot["label"] = f"S{index:02d}"
        with open(args.config, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def bbox(slot):
        xs = [p[0] for p in slot["polygon"]]
        ys = [p[1] for p in slot["polygon"]]
        return min(xs), min(ys), max(xs), max(ys)

    def mouse_callback(events, x, y, flags, params):
        if events == cv2.EVENT_LBUTTONDOWN:
            config["slots"].append({
                "id": 0,
                "label": "",
                "type": "standard",
                "polygon": [[x, y], [x + args.width, y],
                            [x + args.width, y + args.height], [x, y + args.height]],
            })
            save()
        elif events == cv2.EVENT_RBUTTONDOWN:
            for index, slot in enumerate(config["slots"]):
                x1, y1, x2, y2 = bbox(slot)
                if x1 <= x <= x2 and y1 <= y <= y2:
                    config["slots"].pop(index)
                    save()
                    break

    window = "Places de parking"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, mouse_callback)

    while True:
        canvas = img.copy()
        for slot in config["slots"]:
            pts = np.array(slot["polygon"], dtype=np.int32)
            cv2.polylines(canvas, [pts], True, (255, 0, 255), 2)
            cv2.putText(canvas, slot.get("label", ""), tuple(pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{len(config['slots'])} places | clic gauche : ajouter | clic droit : supprimer | q : quitter",
                    (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(window, canvas)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
