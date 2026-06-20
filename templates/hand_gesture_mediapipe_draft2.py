"""
hand_gesture_mediapipe.py
─────────────────────────
Live hand-gesture detection – no external model file, no mediapipe
framework/proto imports. Compatible with mediapipe 0.10+.

    pip install mediapipe opencv-python
    python hand_gesture_mediapipe.py

Press Q to quit.
"""

import cv2
import mediapipe as mp
import numpy as np

# ── MediaPipe setup ────────────────────────────────────────────────────────────
# Only import the public solutions API – avoids mediapipe.framework entirely
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Landmark indices
WRIST      = 0
THUMB_CMC  = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP  = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP   = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP  = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

# Connection pairs used for the skeleton (mirrors mp_hands.HAND_CONNECTIONS)
CONNECTIONS = [
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP),
    (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP),
    (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP), (MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP), (RING_MCP, RING_PIP), (RING_PIP, RING_DIP),
    (RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP), (PINKY_MCP, PINKY_PIP), (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP), (RING_MCP, PINKY_MCP),
]

# Per-finger colours (BGR) for the skeleton lines
FINGER_COLORS = {
    "thumb":  (  0, 160, 255),   # orange
    "index":  (  0, 255,   0),   # green
    "middle": (255,   0,   0),   # blue
    "ring":   (255,   0, 255),   # magenta
    "pinky":  (  0, 255, 255),   # yellow
    "palm":   (200, 200, 200),   # light grey
}

CONNECTION_COLORS = [
    FINGER_COLORS["thumb"],  FINGER_COLORS["thumb"],  FINGER_COLORS["thumb"],
    FINGER_COLORS["thumb"],
    FINGER_COLORS["index"],  FINGER_COLORS["index"],  FINGER_COLORS["index"],
    FINGER_COLORS["index"],
    FINGER_COLORS["middle"], FINGER_COLORS["middle"], FINGER_COLORS["middle"],
    FINGER_COLORS["middle"],
    FINGER_COLORS["ring"],   FINGER_COLORS["ring"],   FINGER_COLORS["ring"],
    FINGER_COLORS["ring"],
    FINGER_COLORS["pinky"],  FINGER_COLORS["pinky"],  FINGER_COLORS["pinky"],
    FINGER_COLORS["pinky"],
    FINGER_COLORS["palm"],   FINGER_COLORS["palm"],   FINGER_COLORS["palm"],
]


# ── Pure-cv2 skeleton drawing (no mediapipe.framework needed) ──────────────────
def draw_hand_skeleton(frame: np.ndarray, landmarks, color_override=None):
    """Draw connections and landmark dots using only cv2."""
    h, w = frame.shape[:2]

    # Pixel coordinates for all 21 landmarks
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw connections
    for i, (a, b) in enumerate(CONNECTIONS):
        color = color_override or CONNECTION_COLORS[i]
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)

    # Draw landmark dots
    for idx, (x, y) in enumerate(pts):
        # Fingertips are slightly larger
        r = 5 if idx in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP) else 3
        cv2.circle(frame, (x, y), r + 1, (0, 0, 0), -1)   # black border
        cv2.circle(frame, (x, y), r,     (255, 255, 255), -1)  # white fill


# ── Geometry helpers ───────────────────────────────────────────────────────────
def _lm(landmarks, idx):
    l = landmarks[idx]
    return np.array([l.x, l.y, l.z])


def _finger_up(landmarks, tip, pip, mcp) -> bool:
    """True when fingertip is raised above PIP and MCP."""
    return _lm(landmarks, tip)[1] < _lm(landmarks, pip)[1] < _lm(landmarks, mcp)[1]


def _thumb_up(landmarks, handedness: str) -> bool:
    """Thumb extends sideways – compare x-axis after mirroring."""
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

    if thumb and not index and not middle and not ring and not pinky:
        return "Thumbs Up"

    t_tip, t_mcp = _lm(landmarks, THUMB_TIP), _lm(landmarks, THUMB_MCP)
    if (t_tip[1] > t_mcp[1]) and not index and not middle and not ring and not pinky:
        return "Thumbs Down"

    if not thumb and index and middle and not ring and not pinky:
        return "Peace / Victory"

    if not thumb and index and not middle and not ring and not pinky:
        return "Pointing"

    if not thumb and index and not middle and not ring and pinky:
        return "Rock On"

    dist_ti = np.linalg.norm(t_tip[:2] - _lm(landmarks, INDEX_TIP)[:2])
    if dist_ti < 0.07 and middle and ring and pinky:
        return "OK"

    if thumb and not index and not middle and not ring and pinky:
        return "Call Me"

    if not thumb and index and middle and not ring and pinky:
        return "Spider-Man"

    if count == 0:
        return "Fist"
    if count == 5:
        return "Open Hand"
    if count == 3:
        return "Three"
    if count == 4:
        return "Four"

    return f"{count} Finger{'s' if count != 1 else ''}"


# ── Per-frame rendering ────────────────────────────────────────────────────────
def draw_results(frame: np.ndarray, results, handedness_list: list) -> np.ndarray:
    h, w = frame.shape[:2]

    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
        lms = hand_landmarks.landmark

        # Skeleton drawn entirely with cv2 – no mediapipe.framework import
        draw_hand_skeleton(frame, lms)

        side    = handedness_list[idx]
        gesture = classify_gesture(lms, side)
        label   = f"{side}: {gesture}"

        wrist = lms[WRIST]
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

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame – exiting.")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            if results.multi_hand_landmarks:
                handedness_list = [
                    h.classification[0].label
                    for h in results.multi_handedness
                ]
                frame = draw_results(frame, results, handedness_list)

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