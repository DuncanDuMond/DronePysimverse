"""
mission3_hand_gesture.py
────────────────────────
Tracks ONE hand and prints LEFT or RIGHT depending on which half of the
frame the wrist is in.  A configurable dead zone in the centre suppresses
output so small wobbles near the middle don't produce false detections.

Depends on:
    hand_gesture_mediapipe.py  (must be in the same directory)
    hand_landmarker.task       (auto-downloaded by hand_gesture_mediapipe.py)

    pip install mediapipe opencv-python

Press Q to quit.
"""

import sys
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Re-use helpers from the companion script (same directory).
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

# ── Layout constants ───────────────────────────────────────────────────────────
# Dead zone expressed as a fraction of frame width on each side of centre.
# e.g. 0.10  →  the dead zone spans the middle 20 % of the frame.
DEAD_ZONE_HALF = 0.10          # ← tweak to taste (0.05 – 0.20 works well)

# Colours (BGR)
COL_LEFT      = (  0, 200, 255)   # amber
COL_RIGHT     = ( 50, 220,  50)   # green
COL_DEAD      = (120, 120, 120)   # grey
COL_OVERLAY_L = ( 30,  30, 120)   # dark blue tint  – left panel
COL_OVERLAY_R = ( 30, 120,  30)   # dark green tint – right panel
COL_OVERLAY_D = ( 50,  50,  50)   # dark grey tint  – dead zone

ALPHA = 0.18   # tint opacity


# ── Direction detector ─────────────────────────────────────────────────────────
def get_direction(wrist_x_norm: float) -> str | None:
    """
    Return 'LEFT', 'RIGHT', or None (dead zone) given the normalised wrist
    x-coordinate (0.0 = left edge of frame, 1.0 = right edge).

    Note: because the frame is already flipped horizontally the normalised
    coordinate matches the viewer's intuition (left on screen = low x).
    """
    if wrist_x_norm < 0.5 - DEAD_ZONE_HALF:
        return "LEFT"
    if wrist_x_norm > 0.5 + DEAD_ZONE_HALF:
        return "RIGHT"
    return None                    # inside dead zone → no output


# ── Overlay: coloured panel tints + divider lines ─────────────────────────────
def draw_zones(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    left_edge  = int(w * (0.5 - DEAD_ZONE_HALF))
    right_edge = int(w * (0.5 + DEAD_ZONE_HALF))

    overlay = frame.copy()

    # Left panel
    cv2.rectangle(overlay, (0, 0),          (left_edge, h),  COL_OVERLAY_L, -1)
    # Dead zone
    cv2.rectangle(overlay, (left_edge, 0),  (right_edge, h), COL_OVERLAY_D, -1)
    # Right panel
    cv2.rectangle(overlay, (right_edge, 0), (w, h),          COL_OVERLAY_R, -1)

    cv2.addWeighted(overlay, ALPHA, frame, 1 - ALPHA, 0, frame)

    # Divider lines
    cv2.line(frame, (left_edge,  0), (left_edge,  h), (200, 200, 200), 2)
    cv2.line(frame, (right_edge, 0), (right_edge, h), (200, 200, 200), 2)

    # Zone labels (small, top-centre of each zone)
    def label(text, x, col):
        cv2.putText(frame, text, (x, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col,       1, cv2.LINE_AA)

    label("◄ LEFT",   max(left_edge  // 2 - 40, 4), COL_LEFT)
    label("DEAD ZONE", left_edge + 4,               COL_DEAD)
    label("RIGHT ►",  right_edge + 8,               COL_RIGHT)

    return frame


# ── Big direction banner ───────────────────────────────────────────────────────
def draw_banner(frame: np.ndarray, direction: str | None):
    h, w = frame.shape[:2]
    if direction is None:
        return
    text = direction
    col  = COL_LEFT if direction == "LEFT" else COL_RIGHT
    scale, thick = 2.4, 6
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    tx = (w - tw) // 2
    ty = h // 2 + th // 2

    # Shadow
    cv2.putText(frame, text, (tx + 3, ty + 3),
                cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    # Main
    cv2.putText(frame, text, (tx, ty),
                cv2.FONT_HERSHEY_DUPLEX, scale, col, thick, cv2.LINE_AA)


# ── Main loop ──────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check your camera index.")

    print("Mission 3 – Hand Direction Tracker running  (press Q to quit)\n")

    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,                          # only one hand needed
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE,
    )

    last_printed = None   # track last console output to avoid flooding

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame – exiting.")
                break

            frame = cv2.flip(frame, 1)        # mirror so left/right feel natural

            # ── Detection ──────────────────────────────────────────────────────
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result   = detector.detect(mp_image)

            # ── Draw zone tints + dividers ─────────────────────────────────────
            draw_zones(frame)

            # ── Process first (and only) detected hand ─────────────────────────
            direction = None
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                draw_skeleton(frame, landmarks)

                wrist_x = landmarks[WRIST].x   # already normalised 0-1
                direction = get_direction(wrist_x)

                # Print to console only when direction changes
                if direction != last_printed:
                    if direction is not None:
                        print(direction.lower())
                    last_printed = direction

            # ── Draw big direction banner ──────────────────────────────────────
            draw_banner(frame, direction)

            # ── HUD ────────────────────────────────────────────────────────────
            cv2.putText(frame,
                        "Hand Direction  |  Q = quit",
                        (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow("Mission 3 – Hand Direction", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nCamera released. Bye!")


if __name__ == "__main__":
    main()