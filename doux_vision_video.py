"""
doux.vision.video — Object tracking from any video file → OSC → Max for Live

TWO MODES:
  1. Simple (no model required) — background subtraction, works on anything
  2. Full (YOLO + Supervision ByteTrack) — per-person tracking with stable IDs

Install:
  pip3 install supervision ultralytics opencv-python python-osc --break-system-packages

Usage:
  # Simple mode — any video, no model download
  python3 doux_vision_video.py --video game.mp4

  # Full mode — downloads yolov8n.pt on first run (~6MB)
  python3 doux_vision_video.py --video game.mp4 --track

  # Show visual overlay
  python3 doux_vision_video.py --video game.mp4 --track --show

  # Fast scrub
  python3 doux_vision_video.py --video game.mp4 --speed 3.0 --show

Put your video file in the same folder as this script, or pass the full path.

OSC addresses (port 7920) — SIMPLE MODE:
  /doux/vision/x          — horizontal position of largest motion (0-127)
  /doux/vision/y          — vertical position of largest motion (0-127)
  /doux/vision/velocity   — size/energy of largest motion blob (0-127)
  /doux/vision/density    — total motion in frame (0-127)

OSC addresses (port 7920) — FULL TRACKING MODE (adds):
  /doux/vision/obj0/x     — tracker ID 0 X position (0-127)
  /doux/vision/obj0/y     — tracker ID 0 Y position (0-127)
  /doux/vision/obj1/x     — tracker ID 1 X position (0-127)
  /doux/vision/obj1/y     — tracker ID 1 Y position (0-127)
  /doux/vision/obj2/x     — tracker ID 2 X position (0-127)
  /doux/vision/obj2/y     — tracker ID 2 Y position (0-127)
  /doux/vision/count      — number of objects currently tracked (0-127)
"""

import cv2
import numpy as np
import argparse
import time
from pythonosc import udp_client

OSC_HOST    = "127.0.0.1"
OSC_PORT    = 7920
DENSITY_MAX = 50000  # tune: pixel area of motion that maps to 127
MAX_TRACKED = 3      # how many individual objects to send X/Y for

client = udp_client.SimpleUDPClient(OSC_HOST, OSC_PORT)

def send(address, value):
    client.send_message(address, float(value))


# ── SIMPLE MODE — background subtraction, no model needed ────────────────────

def run_simple(cap, fps, speed, show):
    fgbg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=40, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    frame_count = 0
    start_time  = time.time()
    delay       = (1.0 / fps) / speed

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        frame = cv2.resize(frame, (640, 360))
        h, w = frame.shape[:2]

        fgmask = fgbg.apply(frame)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        x_norm   = 64
        y_norm   = 64
        vel_norm = 0
        density  = round(min(127, (np.sum(fgmask > 0) / DENSITY_MAX) * 127))

        if contours:
            largest = max(contours, key=cv2.contourArea)
            area    = cv2.contourArea(largest)
            if area > 200:
                M = cv2.moments(largest)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    x_norm   = round((cx / w) * 127)
                    y_norm   = round((cy / h) * 127)
                    vel_norm = round(min(127, area / 500))
                    if show:
                        cv2.drawContours(frame, [largest], -1, (0, 255, 0), 2)
                        cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)

        send("/doux/vision/x",        x_norm)
        send("/doux/vision/y",        y_norm)
        send("/doux/vision/velocity", vel_norm)
        send("/doux/vision/density",  density)

        secs = frame_count / fps
        print(f"[{int(secs//60):02d}:{secs%60:05.2f}] X:{x_norm:3d} Y:{y_norm:3d} Vel:{vel_norm:3d} Density:{density:3d}")

        if show:
            cv2.imshow("doux.vision", frame)
            cv2.imshow("motion", fgmask)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        expected = start_time + (frame_count * delay)
        sleep_for = expected - time.time()
        if sleep_for > 0:
            time.sleep(sleep_for)


# ── FULL MODE — YOLO + Supervision ByteTrack ──────────────────────────────────

def run_tracked(cap, fps, speed, show):
    try:
        import supervision as sv
        from inference import get_model
    except ImportError:
        print("[ERROR] Missing packages. Run:")
        print("  pip3 install supervision inference --break-system-packages")
        return

    # RF-DETR basketball model — detects: ball, player, referee, jersey numbers,
    # player-in-possession, player-jump-shot, player-shot-block, ball-in-basket
    ROBOFLOW_API_KEY = "BjqYbCM5e0r0mBSVfwh9"
    model    = get_model("basketball-player-detection-3-ycjdo/8", api_key=ROBOFLOW_API_KEY)
    tracker  = sv.ByteTrack()
    smoother = sv.DetectionsSmoother()

    if show:
        try:
            box_annotator = sv.BoundingBoxAnnotator()
        except AttributeError:
            box_annotator = sv.RoundBoxAnnotator()
        try:
            trace_annotator = sv.TraceAnnotator()
        except AttributeError:
            trace_annotator = None
        try:
            label_annotator = sv.LabelAnnotator()
        except AttributeError:
            label_annotator = None

    frame_count = 0
    start_time  = time.time()
    delay       = (1.0 / fps) / speed

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        frame = cv2.resize(frame, (640, 360))
        h, w = frame.shape[:2]

        results    = model.infer(frame)[0]
        detections = sv.Detections.from_inference(results)
        detections = tracker.update_with_detections(detections)
        detections = smoother.update_with_detections(detections)

        count = min(len(detections), 127)
        send("/doux/vision/count", float(count))

        # aggregate density — total bounding box area
        total_area = 0
        for i, bbox in enumerate(detections.xyxy):
            x1, y1, x2, y2 = bbox
            total_area += (x2 - x1) * (y2 - y1)
        density = round(min(127, (total_area / (w * h)) * 127 * 3))
        send("/doux/vision/density", float(density))

        # ball tracking — RF-DETR class 0 is ball
        ball_x, ball_y = 64.0, 64.0
        shot_trigger   = 0.0
        if hasattr(results, 'predictions'):
            for pred in results.predictions:
                if pred.class_name == 'ball':
                    ball_x = round((pred.x / w) * 127)
                    ball_y = round((pred.y / h) * 127)
                if pred.class_name in ('ball-in-basket', 'player-jump-shot', 'player-shot-block'):
                    shot_trigger = 127.0
        send("/doux/vision/ball_x",     ball_x)
        send("/doux/vision/ball_y",     ball_y)
        send("/doux/vision/shot",       shot_trigger)

        # per-object X/Y for first MAX_TRACKED objects
        for i in range(MAX_TRACKED):
            if i < len(detections):
                x1, y1, x2, y2 = detections.xyxy[i]
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                x_norm = round((cx / w) * 127)
                y_norm = round((cy / h) * 127)
            else:
                x_norm = 64
                y_norm = 64
            send(f"/doux/vision/obj{i}/x", float(x_norm))
            send(f"/doux/vision/obj{i}/y", float(y_norm))

        # also send primary object as /x /y /velocity for M4L compatibility
        if len(detections) > 0:
            x1, y1, x2, y2 = detections.xyxy[0]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)
            send("/doux/vision/x",        round((cx / w) * 127))
            send("/doux/vision/y",        round((cy / h) * 127))
            send("/doux/vision/velocity", round(min(127, area / 2000)))
        else:
            send("/doux/vision/x",        64.0)
            send("/doux/vision/y",        64.0)
            send("/doux/vision/velocity", 0.0)

        secs = frame_count / fps
        ids  = detections.tracker_id if detections.tracker_id is not None else []
        print(f"[{int(secs//60):02d}:{secs%60:05.2f}] Objects:{count} IDs:{list(ids[:5])} Density:{density}")

        if show:
            annotated = box_annotator.annotate(frame.copy(), detections=detections)
            if trace_annotator:
                annotated = trace_annotator.annotate(annotated, detections=detections)
            if label_annotator:
                labels = [f"#{tid}" for tid in (detections.tracker_id if detections.tracker_id is not None else [])]
                annotated = label_annotator.annotate(annotated, detections=detections, labels=labels)
            cv2.imshow("doux.vision", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        expected = start_time + (frame_count * delay)
        sleep_for = expected - time.time()
        if sleep_for > 0:
            time.sleep(sleep_for)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def run(video_path, speed=1.0, show=False, track=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        return

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mode  = "YOLO+ByteTrack" if track else "background subtraction"

    print(f"\n[doux.vision] {video_path}")
    print(f"[CONFIG] {fps:.1f}fps | {total} frames | Speed:{speed}x | Mode:{mode} | OSC→{OSC_HOST}:{OSC_PORT}\n")

    if track:
        run_tracked(cap, fps, speed, show)
    else:
        run_simple(cap, fps, speed, show)

    cap.release()
    if show:
        cv2.destroyAllWindows()
    print("\n[doux.vision] Complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--show",  action="store_true", help="Show tracking overlay window")
    parser.add_argument("--track", action="store_true", help="Use YOLO+ByteTrack (requires ultralytics)")
    args = parser.parse_args()
    run(video_path=args.video, speed=args.speed, show=args.show, track=args.track)