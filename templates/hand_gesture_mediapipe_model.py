import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2

# ── Drawing helpers ────────────────────────────────────────────────────────────
mp_hands     = mp.solutions.hands
mp_drawing   = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles


def draw_landmarks_on_frame(frame: np.ndarray, detection_result) -> np.ndarray:
    """Overlay hand landmarks and gesture labels onto an BGR frame."""
    annotated = frame.copy()

    if not detection_result or not detection_result.hand_landmarks:
        return annotated

    for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):

        # Convert to proto format expected by mp_drawing
        proto_list = landmark_pb2.NormalizedLandmarkList()
        proto_list.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
            for lm in hand_landmarks
        ])

        mp_drawing.draw_landmarks(
            annotated,
            proto_list,
            mp_hands.HAND_CONNECTIONS,
            mp_draw_styles.get_default_hand_landmarks_style(),
            mp_draw_styles.get_default_hand_connections_style(),
        )

        # ── Gesture label ──────────────────────────────────────────────────────
        gesture_label = "No gesture"
        if detection_result.gestures and idx < len(detection_result.gestures):
            top = detection_result.gestures[idx][0]
            gesture_label = f"{top.category_name}  ({top.score:.0%})"

        # ── Handedness label ───────────────────────────────────────────────────
        hand_label = ""
        if detection_result.handedness and idx < len(detection_result.handedness):
            hand_label = detection_result.handedness[idx][0].display_name

        # ── Position text near the wrist landmark ─────────────────────────────
        h, w = annotated.shape[:2]
        wrist = hand_landmarks[0]
        cx, cy = int(wrist.x * w), int(wrist.y * h)
        y_offset = max(cy - 20, 20)

        cv2.putText(annotated, f"{hand_label}: {gesture_label}",
                    (cx - 60, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

    return annotated


# ── MediaPipe GestureRecognizer setup ─────────────────────────────────────────
# Uses GestureRecognizer (superset of HandLandmarker – gives landmarks + gestures)
# Model file: https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
# Place it in the same directory as this script, or update the path below.
MODEL_PATH = "gesture_recognizer.task"

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.GestureRecognizerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
recognizer = vision.GestureRecognizer.create_from_options(options)


# ── Live camera loop ───────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check your camera index.")

    print("Hand Gesture Detection running – press  Q  to quit.")

    frame_ts = 0  # monotonically increasing timestamp for MediaPipe

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Mirror the frame for a natural selfie-view
        frame = cv2.flip(frame, 1)

        # Convert BGR → RGB and wrap in mp.Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Run inference (IMAGE mode – synchronous)
        result = recognizer.recognize(mp_image)

        # Draw and display
        annotated = draw_landmarks_on_frame(frame, result)

        # HUD
        cv2.putText(annotated, "Hand Gesture Detection | Q = quit",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Hand Gesture Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_ts += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Camera released. Bye!")


if __name__ == "__main__":
    main()