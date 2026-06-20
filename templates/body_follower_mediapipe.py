"""
body_follower_mediapipe.py
──────────────────────────
Live full-body pose detection & classification using the mediapipe Tasks API (0.10+).
The required model is downloaded automatically on the first run.

    pip install mediapipe opencv-python
    python body_follower_mediapipe.py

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
MODEL_FILE = "pose_landmarker_full.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
)

if not os.path.exists(MODEL_FILE):
    print(f"[INFO] Downloading model → {MODEL_FILE} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    print("[INFO] Download complete.")

# ── Landmark indices (BlazePose 33-point topology) ─────────────────────────────
NOSE            = 0
LEFT_EYE_INNER  = 1;  LEFT_EYE        = 2;  LEFT_EYE_OUTER  = 3
RIGHT_EYE_INNER = 4;  RIGHT_EYE       = 5;  RIGHT_EYE_OUTER = 6
LEFT_EAR        = 7;  RIGHT_EAR       = 8
MOUTH_LEFT      = 9;  MOUTH_RIGHT     = 10
LEFT_SHOULDER   = 11; RIGHT_SHOULDER  = 12
LEFT_ELBOW      = 13; RIGHT_ELBOW     = 14
LEFT_WRIST      = 15; RIGHT_WRIST     = 16
LEFT_PINKY      = 17; RIGHT_PINKY     = 18
LEFT_INDEX      = 19; RIGHT_INDEX     = 20
LEFT_THUMB      = 21; RIGHT_THUMB     = 22
LEFT_HIP        = 23; RIGHT_HIP       = 24
LEFT_KNEE       = 25; RIGHT_KNEE      = 26
LEFT_ANKLE      = 27; RIGHT_ANKLE     = 28
LEFT_HEEL       = 29; RIGHT_HEEL      = 30
LEFT_FOOT_INDEX = 31; RIGHT_FOOT_INDEX= 32

# ── Skeleton connection pairs ──────────────────────────────────────────────────
CONNECTIONS = [
    # Face
    (LEFT_EAR, LEFT_EYE), (LEFT_EYE, NOSE), (NOSE, RIGHT_EYE),
    (RIGHT_EYE, RIGHT_EAR), (MOUTH_LEFT, MOUTH_RIGHT),
    # Torso
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    # Left arm
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
    (LEFT_WRIST, LEFT_INDEX), (LEFT_WRIST, LEFT_PINKY), (LEFT_WRIST, LEFT_THUMB),
    (LEFT_INDEX, LEFT_PINKY),
    # Right arm
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
    (RIGHT_WRIST, RIGHT_INDEX), (RIGHT_WRIST, RIGHT_PINKY), (RIGHT_WRIST, RIGHT_THUMB),
    (RIGHT_INDEX, RIGHT_PINKY),
    # Left leg
    (LEFT_HIP, LEFT_KNEE), (LEFT_KNEE, LEFT_ANKLE),
    (LEFT_ANKLE, LEFT_HEEL), (LEFT_HEEL, LEFT_FOOT_INDEX),
    (LEFT_ANKLE, LEFT_FOOT_INDEX),
    # Right leg
    (RIGHT_HIP, RIGHT_KNEE), (RIGHT_KNEE, RIGHT_ANKLE),
    (RIGHT_ANKLE, RIGHT_HEEL), (RIGHT_HEEL, RIGHT_FOOT_INDEX),
    (RIGHT_ANKLE, RIGHT_FOOT_INDEX),
]

# BGR colour palette per body region
_C = dict(
    face     = (220, 220,   0),
    torso    = (200, 200, 200),
    arm_l    = (  0, 255,   0),
    arm_r    = (  0, 160, 255),
    hand_l   = (  0, 200,   0),
    hand_r   = (  0, 100, 255),
    leg_l    = (255,   0, 255),
    leg_r    = (255, 140,   0),
    foot_l   = (180,   0, 180),
    foot_r   = (200, 100,   0),
)

CONNECTION_COLORS = [
    # Face (5)
    _C["face"], _C["face"], _C["face"], _C["face"], _C["face"],
    # Torso (4)
    _C["torso"], _C["torso"], _C["torso"], _C["torso"],
    # Left arm (2) + left hand (3+1)
    _C["arm_l"], _C["arm_l"],
    _C["hand_l"], _C["hand_l"], _C["hand_l"], _C["hand_l"],
    # Right arm (2) + right hand (3+1)
    _C["arm_r"], _C["arm_r"],
    _C["hand_r"], _C["hand_r"], _C["hand_r"], _C["hand_r"],
    # Left leg (2) + left foot (3)
    _C["leg_l"], _C["leg_l"],
    _C["foot_l"], _C["foot_l"], _C["foot_l"],
    # Right leg (2) + right foot (3)
    _C["leg_r"], _C["leg_r"],
    _C["foot_r"], _C["foot_r"], _C["foot_r"],
]

# Joints that get a larger dot
KEY_JOINTS = {
    NOSE,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    LEFT_KNEE, RIGHT_KNEE,
    LEFT_ANKLE, RIGHT_ANKLE,
}


# ── Pure-cv2 skeleton drawing ──────────────────────────────────────────────────
def draw_skeleton(frame: np.ndarray, landmarks, visibility_threshold: float = 0.5):
    """Draw body skeleton using only cv2 primitives."""
    h, w = frame.shape[:2]
    pts  = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    vis  = [lm.visibility for lm in landmarks]

    for i, (a, b) in enumerate(CONNECTIONS):
        if vis[a] < visibility_threshold or vis[b] < visibility_threshold:
            continue
        cv2.line(frame, pts[a], pts[b], CONNECTION_COLORS[i], 2, cv2.LINE_AA)

    for idx, (x, y) in enumerate(pts):
        if vis[idx] < visibility_threshold:
            continue
        r = 6 if idx in KEY_JOINTS else 3
        cv2.circle(frame, (x, y), r + 1, (0, 0, 0),       -1)
        cv2.circle(frame, (x, y), r,     (255, 255, 255),  -1)


# ── Geometry helpers ───────────────────────────────────────────────────────────
def _lm(landmarks, idx) -> np.ndarray:
    l = landmarks[idx]
    return np.array([l.x, l.y, l.z])


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b (in degrees), using only x-y plane."""
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


def _vis(landmarks, *indices, threshold: float = 0.5) -> bool:
    """True when all given landmark indices meet the visibility threshold."""
    return all(landmarks[i].visibility >= threshold for i in indices)


# ── Pose classifier ────────────────────────────────────────────────────────────
def classify_pose(landmarks) -> str:
    """
    Classify the overall body pose from BlazePose landmarks.
    Returns a human-readable label string.
    """
    ls  = _lm(landmarks, LEFT_SHOULDER)
    rs  = _lm(landmarks, RIGHT_SHOULDER)
    lh  = _lm(landmarks, LEFT_HIP)
    rh  = _lm(landmarks, RIGHT_HIP)
    lk  = _lm(landmarks, LEFT_KNEE)
    rk  = _lm(landmarks, RIGHT_KNEE)
    la  = _lm(landmarks, LEFT_ANKLE)
    ra  = _lm(landmarks, RIGHT_ANKLE)
    le  = _lm(landmarks, LEFT_ELBOW)
    re  = _lm(landmarks, RIGHT_ELBOW)
    lw  = _lm(landmarks, LEFT_WRIST)
    rw  = _lm(landmarks, RIGHT_WRIST)
    nos = _lm(landmarks, NOSE)

    # Mid-points
    mid_shoulder = (ls + rs) / 2
    mid_hip      = (lh + rh) / 2

    # --- Key angles ---
    left_knee_angle  = _angle(lh, lk, la)
    right_knee_angle = _angle(rh, rk, ra)
    left_hip_angle   = _angle(ls, lh, lk)
    right_hip_angle  = _angle(rs, rh, rk)
    left_elbow_angle = _angle(ls, le, lw)
    right_elbow_angle= _angle(rs, re, rw)

    # Vertical reference: y increases downward in image coords
    body_vertical = mid_hip[1] - mid_shoulder[1]   # >0 when standing upright

    wrists_above_shoulders = (lw[1] < ls[1]) and (rw[1] < rs[1])
    one_wrist_up = (lw[1] < ls[1]) != (rw[1] < rs[1])

    knees_bent   = (left_knee_angle  < 140) and (right_knee_angle  < 140)
    knees_straight = (left_knee_angle  > 160) and (right_knee_angle  > 160)

    hips_low     = mid_hip[1] > mid_shoulder[1] + 0.35  # hips below shoulders by 35 % of frame

    torso_upright = body_vertical > 0.15           # shoulders clearly above hips
    torso_leaned  = abs(body_vertical) < 0.10      # roughly horizontal body

    # ── T-Pose ────────────────────────────────────────────────────────────────
    if (wrists_above_shoulders or
        (abs(lw[1] - ls[1]) < 0.08 and abs(rw[1] - rs[1]) < 0.08)):
        if left_elbow_angle > 150 and right_elbow_angle > 150:
            return "T-Pose"

    # ── Hands Raised ──────────────────────────────────────────────────────────
    if wrists_above_shoulders:
        return "Hands Up"

    # ── One Hand Raised ────────────────────────────────────────────────────────
    if one_wrist_up:
        side = "Left" if lw[1] < ls[1] else "Right"
        return f"{side} Hand Up"

    # ── Squat ─────────────────────────────────────────────────────────────────
    if knees_bent and hips_low and torso_upright:
        if left_knee_angle < 100 and right_knee_angle < 100:
            return "Deep Squat"
        return "Squat"

    # ── Lunge ─────────────────────────────────────────────────────────────────
    if torso_upright:
        knee_diff = abs(left_knee_angle - right_knee_angle)
        if knee_diff > 30:
            forward = "Left" if left_knee_angle < right_knee_angle else "Right"
            if min(left_knee_angle, right_knee_angle) < 130:
                return f"{forward} Lunge"

    # ── Sitting ───────────────────────────────────────────────────────────────
    if (left_hip_angle < 120 or right_hip_angle < 120) and knees_bent:
        return "Sitting"

    # ── Leaning / Horizontal body (e.g. plank) ────────────────────────────────
    if torso_leaned:
        # Check if wrists are near the ground (high y value)
        if lw[1] > 0.7 and rw[1] > 0.7:
            return "Plank"
        return "Leaning"

    # ── Arms Crossed (wrists cross the body midline) ──────────────────────────
    mid_x = mid_shoulder[0]
    if lw[0] > mid_x and rw[0] < mid_x:
        return "Arms Crossed"

    # ── Standing – sub-classify by arm position ────────────────────────────────
    if knees_straight and torso_upright:
        arms_relaxed = (
            left_elbow_angle  > 150 and
            right_elbow_angle > 150 and
            not wrists_above_shoulders
        )
        if arms_relaxed:
            return "Standing"
        if left_elbow_angle < 100 and right_elbow_angle < 100:
            return "Standing – Elbows Bent"
        return "Standing"

    return "Standing"


# ── Per-frame rendering ────────────────────────────────────────────────────────
def draw_results(frame: np.ndarray, detection_result) -> np.ndarray:
    h, w = frame.shape[:2]

    if not detection_result.pose_landmarks:
        return frame

    for idx, landmarks in enumerate(detection_result.pose_landmarks):
        draw_skeleton(frame, landmarks)

        pose  = classify_pose(landmarks)
        label = f"Pose: {pose}"

        # Anchor label near the nose / top of the detected person
        nose = landmarks[NOSE]
        cx   = int(nose.x * w)
        cy   = max(int(nose.y * h) - 20, 20)

        cv2.putText(frame, label, (cx - 80, cy + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (cx - 80, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 255, 180), 2, cv2.LINE_AA)

    return frame


# ── Main loop ──────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check your camera index.")

    print("Body Pose Follower running  –  press  Q  to quit.")

    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.IMAGE,
    )

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame – exiting.")
                break

            frame = cv2.flip(frame, 1)

            # Convert BGR → RGB and wrap in mp.Image (Tasks API format)
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = detector.detect(mp_image)
            frame  = draw_results(frame, result)

            cv2.putText(frame, "Body Pose Follower  |  Q = quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Body Pose Follower", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera released. Bye!")


if __name__ == "__main__":
    main()