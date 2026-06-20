"""
hand_gesture_mediapipe.py
─────────────────────────
Live hand-gesture detection using MediaPipe's bundled Hands solution.
No external model file required – just run:

    pip install mediapipe opencv-python
    python hand_gesture_mediapipe.py

Press Q to quit.
"""

import cv2
import mediapipe as mp
import numpy as np

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands       = mp.solutions.hands
mp_drawing     = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles

# Landmark indices (for readability)
WRIST      = 0
THUMB_CMC  = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP  = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP   = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP  = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20


# ── Geometry helpers ───────────────────────────────────────────────────────────
def _lm(landmarks, idx):
    """Return (x, y, z) numpy array for a landmark index."""
    l = landmarks[idx]
    return np.array([l.x, l.y, l.z])


def _finger_extended(landmarks, tip_idx, pip_idx, mcp_idx) -> bool:
    """True when finger tip is raised above PIP and MCP (y decreases upward)."""
    tip = _lm(landmarks, tip_idx)
    pip = _lm(landmarks, pip_idx)
    mcp = _lm(landmarks, mcp_idx)
    return tip[1] < pip[1] < mcp[1]


def _thumb_extended(landmarks, handedness: str) -> bool:
    """Thumb extends horizontally, so use x-axis comparison."""
    tip = _lm(landmarks, THUMB_TIP)
    ip  = _lm(landmarks, THUMB_IP)
    mcp = _lm(landmarks, THUMB_MCP)
    # After mirroring: Right hand thumb extends left (smaller x), Left extends right
    if handedness == "Right":
        return tip[0] < ip[0] < mcp[0]
    else:
        return tip[0] > ip[0] > mcp[0]


# ── Gesture classifier ─────────────────────────────────────────────────────────
def classify_gesture(landmarks, handedness: str) -> str:
    """Rule-based gesture recognition from 21 hand landmarks."""
    thumb  = _thumb_extended(landmarks, handedness)
    index  = _finger_extended(landmarks, INDEX_TIP,  INDEX_PIP,  INDEX_MCP)
    middle = _finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
    ring   = _finger_extended(landmarks, RING_TIP,   RING_PIP,   RING_MCP)
    pinky  = _finger_extended(landmarks, PINKY_TIP,  PINKY_PIP,  PINKY_MCP)

    count = sum([thumb, index, middle, ring, pinky])

    # ── Named gestures ─────────────────────────────────────────────────────────
    if thumb and not index and not middle and not ring and not pinky:
        return "Thumbs Up"

    thumb_tip = _lm(landmarks, THUMB_TIP)
    thumb_mcp = _lm(landmarks, THUMB_MCP)
    if (thumb_tip[1] > thumb_mcp[1]) and not index and not middle and not ring and not pinky:
        return "Thumbs Down"

    if not thumb and index and middle and not ring and not pinky:
        return "Peace / Victory"

    if not thumb and index and not middle and not ring and not pinky:
        return "Pointing"

    if not thumb and index and not middle and not ring and pinky:
        return "Rock On"

    t_tip  = _lm(landmarks, THUMB_TIP)
    i_tip  = _lm(landmarks, INDEX_TIP)
    dist   = np.linalg.norm(t_tip[:2] - i_tip[:2])
    if dist < 0.07 and middle and ring and pinky:
        return "OK"

    if thumb and not index and not middle and not ring and pinky:
        return "Call Me"

    if not thumb and index and middle and not ring and pinky:
        return "Spider-Man"

    # ── Count-based fallbacks ──────────────────────────────────────────────────
    if count == 0:
        return "Fist"
    if count == 5:
        return "Open Hand"
    if count == 3:
        return "Three"
    if count == 4:
        return "Four"

    return f"{count} Finger{'s' if count != 1 else ''}"


# ── Drawing ────────────────────────────────────────────────────────────────────
def draw_results(frame: np.ndarray, results, handedness_list: list) -> np.ndarray:
    h, w = frame.shape[:2]

    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

        # Skeleton overlay
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_draw_styles.get_default_hand_landmarks_style(),
            mp_draw_styles.get_default_hand_connections_style(),
        )

        side    = handedness_list[idx]
        gesture = classify_gesture(hand_landmarks.landmark, side)

        # Anchor label near the wrist
        wrist = hand_landmarks.landmark[WRIST]
        cx, cy = int(wrist.x * w), int(wrist.y * h)
        label_y = max(cy - 30, 24)
        label   = f"{side}: {gesture}"

        # Drop-shadow for readability on any background
        cv2.putText(frame, label, (cx - 65, label_y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (cx - 65, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2, cv2.LINE_AA)

    return frame


# ── Main loop ──────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check your camera index.")

    print("Hand Gesture Detection running  –  press  Q  to quit.")

    with mp_hands.Hands(
        model_complexity=1,        # 0 = faster, 1 = more accurate
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame – exiting.")
                break

            # Mirror for natural selfie-view
            frame = cv2.flip(frame, 1)

            # MediaPipe expects RGB, mark as non-writeable for a speed boost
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

            # HUD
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