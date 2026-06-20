"""
mission4_body_follower.py
=========================
Jump Detection using MediaPipe Pose Landmarks

METHODS TO DETECT A JUMP
--------------------------

1. HIP VERTICAL DISPLACEMENT (Primary method)
   - Track the Y-coordinate of the left/right hip landmarks over time.
   - When a person jumps, the hips rise significantly above their "ground baseline".
   - A jump is flagged when hip_y drops below (baseline_y - threshold).
   - Pros: robust, hips are stable landmarks.
   - Cons: requires calibration of the baseline.

2. FEET VISIBILITY / FOOT LANDMARK LOSS
   - The ankle/heel/foot landmarks disappear (low visibility score) when feet
     leave the frame or are ambiguous mid-air.
   - A sudden drop in visibility for BOTH feet simultaneously suggests a jump.
   - Pros: very simple to implement.
   - Cons: unreliable if feet are already out of frame.

3. BILATERAL ANKLE ELEVATION
   - Track both ankle Y-coordinates. When both rise above a threshold relative
     to their resting position at the same time, a jump is detected.
   - More specific than hips because ankles move the most during a jump.
   - Pros: precise, doesn't require the full body in frame.
   - Cons: sensitive to noise; smoothing needed.

4. VERTICAL VELOCITY OF KEY LANDMARKS (Physics-based)
   - Compute frame-to-frame velocity of hip or ankle Y-coordinate.
   - A jump has two phases: upward velocity (negative dY in image coords)
     followed by downward velocity (positive dY). Detecting the sign change
     (zero-crossing) after a strong upward impulse confirms a jump.
   - Pros: catches the intent of jumping, not just the peak.
   - Cons: requires enough FPS for reliable velocity estimation.

5. BODY-HEIGHT RATIO CHANGE
   - Compute the ratio: (shoulder_y - ankle_y) / frame_height.
   - When airborne, the body's apparent height in the frame changes because
     the person moves up while feet lose ground contact.
   - Pros: normalizes for distance from camera.
   - Cons: complex; works best with a fixed camera.

IMPLEMENTATION BELOW: Methods 1 + 3 + 4 combined (most reliable hybrid).
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# ─── MediaPipe Setup ─────────────────────────────────────────────────────────
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ─── Landmark indices we care about ──────────────────────────────────────────
LEFT_HIP    = mp_pose.PoseLandmark.LEFT_HIP
RIGHT_HIP   = mp_pose.PoseLandmark.RIGHT_HIP
LEFT_ANKLE  = mp_pose.PoseLandmark.LEFT_ANKLE
RIGHT_ANKLE = mp_pose.PoseLandmark.RIGHT_ANKLE


# ─── JumpDetector ─────────────────────────────────────────────────────────────
class JumpDetector:
    """
    Detects jumps using three complementary methods:
      A) Hip vertical displacement vs. calibrated baseline
      B) Bilateral ankle elevation
      C) Vertical velocity sign-change (upward impulse → downward return)
    """

    def __init__(
        self,
        history_len: int = 30,          # frames kept in history
        calibration_frames: int = 30,   # frames used to compute ground baseline
        hip_threshold: float = 0.07,    # fraction of frame height to count as "up"
        ankle_threshold: float = 0.06,
        velocity_threshold: float = 0.008,  # normalised units/frame
    ):
        self.history_len        = history_len
        self.calibration_frames = calibration_frames
        self.hip_threshold      = hip_threshold
        self.ankle_threshold    = ankle_threshold
        self.velocity_threshold = velocity_threshold

        # Rolling histories (normalised Y, 0 = top, 1 = bottom)
        self.hip_y_history    = deque(maxlen=history_len)
        self.ankle_y_history  = deque(maxlen=history_len)

        # Baseline (ground-level) Y positions
        self.hip_baseline   = None
        self.ankle_baseline = None
        self._calib_hip     = []
        self._calib_ankle   = []
        self.calibrated     = False

        # State
        self.is_jumping      = False
        self.jump_count      = 0
        self._was_airborne   = False   # for counting discrete jumps

    # ── helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _mean_y(lm_list, *indices) -> float | None:
        """Average normalised Y of the given landmark indices."""
        ys = []
        for idx in indices:
            lm = lm_list[idx.value]
            if lm.visibility > 0.4:
                ys.append(lm.y)
        return float(np.mean(ys)) if ys else None

    def _calibrate(self, hip_y: float, ankle_y: float):
        """Accumulate frames to establish resting baseline."""
        self._calib_hip.append(hip_y)
        self._calib_ankle.append(ankle_y)
        if len(self._calib_hip) >= self.calibration_frames:
            self.hip_baseline   = float(np.mean(self._calib_hip))
            self.ankle_baseline = float(np.mean(self._calib_ankle))
            self.calibrated     = True

    # ── main update ──────────────────────────────────────────────────────────
    def update(self, landmarks) -> dict:
        """
        Call once per frame with pose.landmark list.
        Returns a result dict with jump state and debug values.
        """
        lm = landmarks

        hip_y   = self._mean_y(lm, LEFT_HIP, RIGHT_HIP)
        ankle_y = self._mean_y(lm, LEFT_ANKLE, RIGHT_ANKLE)

        if hip_y is None or ankle_y is None:
            return self._result(hip_y, ankle_y, False, "landmarks_missing")

        # ── Phase 1: calibration ──────────────────────────────────────────
        if not self.calibrated:
            self._calibrate(hip_y, ankle_y)
            return self._result(hip_y, ankle_y, False, "calibrating")

        self.hip_y_history.append(hip_y)
        self.ankle_y_history.append(ankle_y)

        # ── Method A: Hip displacement ────────────────────────────────────
        hip_rise   = self.hip_baseline - hip_y      # positive = above baseline
        method_a   = hip_rise > self.hip_threshold

        # ── Method B: Ankle elevation ─────────────────────────────────────
        ankle_rise = self.ankle_baseline - ankle_y
        method_b   = ankle_rise > self.ankle_threshold

        # ── Method C: Velocity (upward impulse) ───────────────────────────
        method_c = False
        if len(self.hip_y_history) >= 3:
            # velocity = change in Y (negative = moving up in image coords)
            velocity = self.hip_y_history[-1] - self.hip_y_history[-3]
            method_c = velocity < -self.velocity_threshold   # moving upward fast

        # ── Combined decision (majority vote) ─────────────────────────────
        votes      = sum([method_a, method_b, method_c])
        airborne   = votes >= 2

        # Count discrete jumps (rising edge)
        if airborne and not self._was_airborne:
            self.jump_count += 1
        self._was_airborne = airborne
        self.is_jumping    = airborne

        return self._result(
            hip_y, ankle_y, airborne,
            "jump_detected" if airborne else "grounded",
            hip_rise=hip_rise,
            ankle_rise=ankle_rise,
            votes=votes,
            methods=(method_a, method_b, method_c),
        )

    def _result(self, hip_y, ankle_y, airborne, status, **extra) -> dict:
        return dict(
            airborne=airborne,
            jump_count=self.jump_count,
            calibrated=self.calibrated,
            status=status,
            hip_y=hip_y,
            ankle_y=ankle_y,
            hip_baseline=self.hip_baseline,
            ankle_baseline=self.ankle_baseline,
            **extra,
        )


# ─── Drawing helpers ──────────────────────────────────────────────────────────
def draw_hud(frame, result: dict, detector: JumpDetector):
    h, w = frame.shape[:2]
    color_ok   = (0, 220, 0)
    color_jump = (0, 50, 255)
    color_calib= (200, 180, 0)

    if not result["calibrated"]:
        pct = int(100 * len(detector._calib_hip) / detector.calibration_frames)
        cv2.putText(frame, f"Calibrating... {pct}%", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color_calib, 3)
        return

    # Status banner
    label  = "JUMP!" if result["airborne"] else "grounded"
    color  = color_jump if result["airborne"] else color_ok
    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.putText(frame, label, (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 4)

    # Jump counter
    cv2.putText(frame, f"Jumps: {result['jump_count']}", (w - 220, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

    # Debug rows
    debug_lines = [
        f"Hip rise   : {result.get('hip_rise', 0):.3f}  (thr {detector.hip_threshold:.3f})",
        f"Ankle rise : {result.get('ankle_rise', 0):.3f}  (thr {detector.ankle_threshold:.3f})",
        f"Methods A/B/C: {result.get('methods', ('-','-','-'))}  votes={result.get('votes', 0)}",
    ]
    for i, line in enumerate(debug_lines):
        cv2.putText(frame, line, (20, h - 90 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    cap      = cv2.VideoCapture(0)
    detector = JumpDetector(
        calibration_frames=40,
        hip_threshold=0.07,
        ankle_threshold=0.06,
        velocity_threshold=0.008,
    )

    with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        model_complexity=1,
    ) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res   = pose.process(rgb)

            if res.pose_landmarks:
                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame,
                    res.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )
                result = detector.update(res.pose_landmarks.landmark)
            else:
                result = {"calibrated": False, "airborne": False,
                          "jump_count": 0, "status": "no_person"}

            draw_hud(frame, result, detector)
            cv2.imshow("Jump Detector — press Q to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession ended. Total jumps detected: {detector.jump_count}")


if __name__ == "__main__":
    main()