"""
mission3_drone_control.py
─────────────────────────
Controls a pysimverse Drone left / right using hand gestures detected by
the MediaPipe hand-landmarker.

  LEFT  zone  → drone flies left
  DEAD  zone  → drone hovers (no lateral movement)
  RIGHT zone  → drone flies right

Depends on:
    hand_gesture_mediapipe.py  (same directory)
    hand_landmarker.task       (auto-downloaded on first run)
    pysimverse, mediapipe, opencv-python

Press Q to quit (drone will land automatically).
"""

import sys
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pysimverse import Drone
import time

# Re-use helpers from companion script
sys.path.insert(0, os.path.dirname(__file__))
from hand_gesture_mediapipe import (
    MODEL_FILE, MODEL_URL,
    draw_skeleton, WRIST,
)

# ── Auto-download model if needed ─────────────────────────────────────────────
if not os.path.exists(MODEL_FILE):
    import urllib.request
    print(f"[INFO] Downloading model → {MODEL_FILE} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    print("[INFO] Download complete.")

# ── Zone / speed config ────────────────────────────────────────────────────────
DEAD_ZONE_HALF   = 0.10   # fraction of frame width on each side of centre
RC_LATERAL_SPEED = 30     # left_right value sent to drone (–100 to 100)
RC_FORWARD       = 0      # keep drone stationary fore/aft
RC_UP_DOWN       = 0
RC_YAW           = 0

# ── Colours (BGR) ──────────────────────────────────────────────────────────────
COL_LEFT      = (  0, 200, 255)
COL_RIGHT     = ( 50, 220,  50)
COL_DEAD      = (120, 120, 120)
COL_OVERLAY_L = ( 30,  30, 120)
COL_OVERLAY_R = ( 30, 120,  30)
COL_OVERLAY_D = ( 50,  50,  50)
ALPHA         = 0.18


# ── Direction from normalised wrist x ─────────────────────────────────────────
def get_direction(wrist_x: float) -> str | None:
    if wrist_x < 0.5 - DEAD_ZONE_HALF:
        return "LEFT"
    if wrist_x > 0.5 + DEAD_ZONE_HALF:
        return "RIGHT"
    return None


# ── Map direction → RC left_right value ───────────────────────────────────────
def direction_to_rc(direction: str | None) -> int:
    if direction == "LEFT":
        return -RC_LATERAL_SPEED
    if direction == "RIGHT":
        return RC_LATERAL_SPEED
    return 0                      # dead zone → hover


# ── Draw coloured zone panels ──────────────────────────────────────────────────
def draw_zones(frame):
    h, w = frame.shape[:2]
    le = int(w * (0.5 - DEAD_ZONE_HALF))
    re = int(w * (0.5 + DEAD_ZONE_HALF))

    overlay = frame.copy()
    cv2.rectangle(overlay, (0,  0), (le, h), COL_OVERLAY_L, -1)
    cv2.rectangle(overlay, (le, 0), (re, h), COL_OVERLAY_D, -1)
    cv2.rectangle(overlay, (re, 0), (w,  h), COL_OVERLAY_R, -1)
    cv2.addWeighted(overlay, ALPHA, frame, 1 - ALPHA, 0, frame)

    cv2.line(frame, (le, 0), (le, h), (200, 200, 200), 2)
    cv2.line(frame, (re, 0), (re, h), (200, 200, 200), 2)

    def zlabel(text, x, col):
        cv2.putText(frame, text, (x, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, col,       1, cv2.LINE_AA)

    zlabel("◄ LEFT",    max(le // 2 - 40, 4), COL_LEFT)
    zlabel("DEAD ZONE", le + 4,               COL_DEAD)
    zlabel("RIGHT ►",   re + 8,               COL_RIGHT)


# ── Big direction banner ───────────────────────────────────────────────────────
def draw_banner(frame, direction: str | None):
    if direction is None:
        return
    h, w   = frame.shape[:2]
    col    = COL_LEFT if direction == "LEFT" else COL_RIGHT
    scale, thick = 2.4, 6
    (tw, th), _  = cv2.getTextSize(direction, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    tx, ty = (w - tw) // 2, h // 2 + th // 2
    cv2.putText(frame, direction, (tx + 3, ty + 3),
                cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(frame, direction, (tx, ty),
                cv2.FONT_HERSHEY_DUPLEX, scale, col, thick, cv2.LINE_AA)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    # --- Drone setup ----------------------------------------------------------
    drone = Drone()
    drone.connect()
    drone.take_off()
    print("Drone airborne. Hand gesture control active.\n")

    # --- Camera ---------------------------------------------------------------
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        drone.land()
        raise RuntimeError("Cannot open webcam.")

    # --- MediaPipe detector ---------------------------------------------------
    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE,
    )

    last_printed = None

    try:
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame – landing.")
                    break

                frame = cv2.flip(frame, 1)

                # Detection
                rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result   = detector.detect(mp_image)

                # Zone overlay
                draw_zones(frame)

                # Hand → direction → RC
                direction = None
                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_skeleton(frame, landmarks)
                    direction = get_direction(landmarks[WRIST].x)

                left_right = direction_to_rc(direction)

                # Send RC command every frame
                drone.send_rc_control(left_right, RC_FORWARD, RC_UP_DOWN, RC_YAW)

                # Console output (only on change)
                if direction != last_printed:
                    label = direction.lower() if direction else "hover"
                    print(f"[RC] left_right={left_right:+d}  ({label})")
                    last_printed = direction

                # Visuals
                draw_banner(frame, direction)
                cv2.putText(
                    frame,
                    f"RC left_right: {left_right:+d}  |  Q = quit",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
                )

                cv2.imshow("Mission 3 – Drone Hand Control", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        # Always land cleanly
        drone.send_rc_control(0, 0, 0, 0)   # stop movement first
        drone.land()
        time.sleep(1)
        cap.release()
        cv2.destroyAllWindows()
        print("Drone landed. Camera released. Bye!")


if __name__ == "__main__":
    main()