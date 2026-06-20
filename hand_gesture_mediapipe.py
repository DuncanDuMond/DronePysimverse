"""
hand_gesture_mediapipe.py
─────────────────────────
Live hand-gesture detection using the mediapipe Tasks API (0.10+).
The required model is downloaded automatically on the first run.

    pip install mediapipe opencv-python
    python hand_gesture_mediapipe.py

Press Q to quit.
"""

import os
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Model auto-download ────────────────────────────────────────────────────────
MODEL_FILE = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL_FILE):
    print(f"[INFO] Downloading model → {MODEL_FILE} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    print("[INFO] Download complete.")

# ── Landmark indices ───────────────────────────────────────────────────────────
WRIST      = 0
THUMB_CMC  = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP  = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP   = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP  = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

# ── Skeleton connection pairs & per-finger colours (BGR) ───────────────────────
CONNECTIONS = [
    (WRIST, THUMB_CMC),   (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP),
    (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP),   (INDEX_MCP, INDEX_PIP),  (INDEX_PIP, INDEX_DIP),
    (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP),  (MIDDLE_MCP, MIDDLE_PIP),(MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP),    (RING_MCP, RING_PIP),    (RING_PIP, RING_DIP),
    (RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP),   (PINKY_MCP, PINKY_PIP),  (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
    (INDEX_MCP, MIDDLE_MCP),(MIDDLE_MCP, RING_MCP),(RING_MCP, PINKY_MCP),
]

_C = dict(
    thumb  = (  0, 160, 255),
    index  = (  0, 255,   0),
    middle = (255,   0,   0),
    ring   = (255,   0, 255),
    pinky  = (  0, 255, 255),
    palm   = (200, 200, 200),
)
CONNECTION_COLORS = [
    _C["thumb"],  _C["thumb"],  _C["thumb"],  _C["thumb"],
    _C["index"],  _C["index"],  _C["index"],  _C["index"],
    _C["middle"], _C["middle"], _C["middle"], _C["middle"],
    _C["ring"],   _C["ring"],   _C["ring"],   _C["ring"],
    _C["pinky"],  _C["pinky"],  _C["pinky"],  _C["pinky"],
    _C["palm"],   _C["palm"],   _C["palm"],
]
FINGERTIPS = {THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP}


# ── Pure-cv2 skeleton drawing ──────────────────────────────────────────────────
def draw_skeleton(frame: np.ndarray, landmarks):
    """Draw hand skeleton using only cv2 (no mediapipe drawing utilities)."""
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for i, (a, b) in enumerate(CONNECTIONS):
        cv2.line(frame, pts[a], pts[b], CONNECTION_COLORS[i], 2, cv2.LINE_AA)

    for idx, (x, y) in enumerate(pts):
        r = 5 if idx in FINGERTIPS else 3
        cv2.circle(frame, (x, y), r + 1, (0, 0, 0), -1)
        cv2.circle(frame, (x, y), r,     (255, 255, 255), -1)


# ── Geometry helpers ───────────────────────────────────────────────────────────
def _lm(landmarks, idx):
    l = landmarks[idx]
    return np.array([l.x, l.y, l.z])


def _finger_up(landmarks, tip, pip, mcp) -> bool:
    return _lm(landmarks, tip)[1] < _lm(landmarks, pip)[1] < _lm(landmarks, mcp)[1]


def _thumb_up(landmarks, handedness: str) -> bool:
    tip = _lm(landmarks, THUMB_TIP)
    ip  = _lm(landmarks, THUMB_IP)
    mcp = _lm(landmarks, THUMB_MCP)
    return (tip[0] < ip[0] < mcp[0]) if handedness == "Right" \
           else (tip[0] > ip[0] > mcp[0])


# ── Gesture classifier ─────────────────────────────────────────────────────────
def classify_gesture(landmarks, handedness: str) -> str:
    thumb  = _thumb_up(landmarks, handedness)
    index  = _finger_up(landmarks, INDEX_TIP,  INDEX_PIP,  INDEX_MCP)
    middle = _finger_up(landmarks, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
    ring   = _finger_up(landmarks, RING_TIP,   RING_PIP,   RING_MCP)
    pinky  = _finger_up(landmarks, PINKY_TIP,  PINKY_PIP,  PINKY_MCP)
    count  = sum([thumb, index, middle, ring, pinky])

    t_tip = _lm(landmarks, THUMB_TIP)
    t_mcp = _lm(landmarks, THUMB_MCP)
    i_tip = _lm(landmarks, INDEX_TIP)

    if thumb and not index and not middle and not ring and not pinky:
        return "Thumbs Up"
    if (t_tip[1] > t_mcp[1]) and not index and not middle and not ring and not pinky:
        return "Thumbs Down"
    if not thumb and index and middle and not ring and not pinky:
        return "Peace / Victory"
    if not thumb and index and not middle and not ring and not pinky:
        return "Pointing"
    if not thumb and index and not middle and not ring and pinky:
        return "Rock On"
    if np.linalg.norm(t_tip[:2] - i_tip[:2]) < 0.07 and middle and ring and pinky:
        return "OK"
    if thumb and not index and not middle and not ring and pinky:
        return "Call Me"
    if not thumb and index and middle and not ring and pinky:
        return "Spider-Man"
    if count == 0:  return "Fist"
    if count == 5:  return "Open Hand"
    if count == 3:  return "Three"
    if count == 4:  return "Four"
    return f"{count} Finger{'s' if count != 1 else ''}"


# ── Per-frame rendering ────────────────────────────────────────────────────────
def draw_results(frame: np.ndarray, detection_result) -> np.ndarray:
    h, w = frame.shape[:2]

    if not detection_result.hand_landmarks:
        return frame

    for idx, landmarks in enumerate(detection_result.hand_landmarks):
        draw_skeleton(frame, landmarks)

        # Handedness ("Left" / "Right")
        side = "Right"
        if detection_result.handedness and idx < len(detection_result.handedness):
            side = detection_result.handedness[idx][0].display_name

        gesture = classify_gesture(landmarks, side)
        label   = f"{side}: {gesture}"

        wrist = landmarks[WRIST]
        cx, cy = int(wrist.x * w), int(wrist.y * h)
        ly = max(cy - 30, 24)

        cv2.putText(frame, label, (cx - 65, ly + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (cx - 65, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2, cv2.LINE_AA)

    return frame


# ── Main loop ──────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check your camera index.")

    print("Hand Gesture Detection running  –  press  Q  to quit.")

    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE,
    )

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame – exiting.")
                break

            frame = cv2.flip(frame, 1)

            # Convert BGR → RGB and wrap in mp.Image (tasks API format)
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = detector.detect(mp_image)
            frame  = draw_results(frame, result)

            cv2.putText(frame, "Hand Gesture Detection  |  Q = quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Hand Gesture Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera released. Bye!")


if __name__ == "__main__":
    main()