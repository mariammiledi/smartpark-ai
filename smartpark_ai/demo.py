import argparse
import json
import os
import time

import cv2

from smartpark_vision.detector import ParkingDetector, TemporalFilter, apply_temporal, draw_result

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def print_summary(result):
    print(f"Places libres    : {result['free']}/{result['total']}")
    print(f"Places occupees  : {result['occupied']}")
    print(f"Taux d'occupation: {result['occupancy_rate']:.1%}")
    print(f"Vehicules detectes: {result['vehicles_detected']}")
    print(f"Temps d'inference : {result['inference_ms']} ms")
    if result["double_parking"]:
        for alert in result["double_parking"]:
            print(f"ALERTE stationnement sur 2 places : S{alert['slot_ids'][0]:02d} et S{alert['slot_ids'][1]:02d}")


def main():
    parser = argparse.ArgumentParser(description="SmartPark AI - demo de detection d'occupation")
    parser.add_argument("--config", default="configs/cam1_slots.json")
    parser.add_argument("--source", default="data/cam1.png")
    parser.add_argument("--out", default="results")
    parser.add_argument("--model", default="yolov8n-seg.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--double-ratio", type=float, default=0.35)
    parser.add_argument("--frames", type=int, default=None, help="nombre de frames a traiter")
    parser.add_argument("--stride", type=int, default=1, help="traiter 1 frame sur N")
    parser.add_argument("--temporal", type=int, default=5,
                        help="frames consecutives pour confirmer un changement d'etat")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    detector = ParkingDetector(args.config, args.model, args.conf, args.iou, args.double_ratio)
    stem = os.path.splitext(os.path.basename(args.source))[0]
    print(f"Config : {args.config} ({detector.total_slots} places) | modele : {detector.model_name}")

    if not args.source.lower().endswith(VIDEO_EXTENSIONS):
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"Source introuvable : {args.source}")
        result = detector.analyze(frame)
        annotated = draw_result(frame, result)
        image_path = os.path.join(args.out, f"{stem}_annotated.jpg")
        cv2.imwrite(image_path, annotated)
        save_json(os.path.join(args.out, f"{stem}_status.json"), result)
        print_summary(result)
        print(f"Image annotee : {image_path}")
        print(f"Statut JSON   : {os.path.join(args.out, f'{stem}_status.json')}")
        return

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Video introuvable : {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    tracker = TemporalFilter(args.temporal)
    raw_index = 0
    processed = 0
    inference_total = 0.0
    free_samples = []
    alert_frames = 0
    last_result = None
    start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_index % args.stride != 0:
            raw_index += 1
            continue
        raw_index += 1
        result = apply_temporal(detector.analyze(frame), tracker)
        last_result = result
        inference_total += result["inference_ms"]
        free_samples.append(result["free"])
        if result["double_parking"]:
            alert_frames += 1
        annotated = draw_result(frame, result)
        if writer is None:
            h, w = annotated.shape[:2]
            video_path = os.path.join(args.out, f"{stem}_annotated.mp4")
            writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / args.stride, (w, h))
        writer.write(annotated)
        processed += 1
        if args.frames and processed >= args.frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
    if last_result is None:
        raise SystemExit("Aucune frame traitee")

    elapsed = time.perf_counter() - start
    stats = {
        "source": args.source,
        "frames_processed": processed,
        "stride": args.stride,
        "temporal_filter_frames": args.temporal,
        "avg_inference_ms": round(inference_total / processed, 1),
        "avg_fps": round(processed / elapsed, 2),
        "avg_free": round(sum(free_samples) / len(free_samples), 2),
        "frames_with_double_parking": alert_frames,
        "last_status": last_result,
    }
    save_json(os.path.join(args.out, f"{stem}_stats.json"), stats)
    print_summary(last_result)
    print(f"Frames traitees : {processed} | FPS moyen : {stats['avg_fps']}")
    print(f"Video annotee : {os.path.join(args.out, f'{stem}_annotated.mp4')}")


if __name__ == "__main__":
    main()
