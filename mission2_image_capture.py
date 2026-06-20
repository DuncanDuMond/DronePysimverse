from pysimverse import Drone
from pynput import keyboard
import cv2
import time
import os
from datetime import datetime

# --- Screenshot directory ---
SCREENSHOT_DIR = "captured_images"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# --- Flight parameters ---
SPEED = 50
YAW_SPEED = 5

# --- RC state ---
rc = {
    "left_right": 0,
    "forward_backward": 0,
    "up_down": 0,
    "yaw": 0,
}

# --- Shared state ---
pressed_keys = set()
latest_frame = None          # Holds the most recent frame for screenshot
capture_requested = False    # Set to True when Z is pressed

KEY_MAP = {
    "w":         ("forward_backward", +SPEED),
    "s":         ("forward_backward", -SPEED),
    "a":         ("left_right",       -SPEED),
    "d":         ("left_right",       +SPEED),
    "Key.up":    ("up_down",          +SPEED),
    "Key.down":  ("up_down",          -SPEED),
    "Key.left":  ("yaw",              -YAW_SPEED),
    "Key.right": ("yaw",              +YAW_SPEED),
}

# ---------------------------------------------------------------------------
# Keyboard helpers
# ---------------------------------------------------------------------------

def key_name(key):
    try:
        return key.char
    except AttributeError:
        return str(key)

def recompute_rc():
    new_rc = {"left_right": 0, "forward_backward": 0, "up_down": 0, "yaw": 0}
    for k in pressed_keys:
        if k in KEY_MAP:
            axis, value = KEY_MAP[k]
            new_rc[axis] += value
    for axis in new_rc:
        new_rc[axis] = max(-100, min(100, new_rc[axis]))
    rc.update(new_rc)

def on_press(key):
    global capture_requested
    name = key_name(key)

    if name == "Key.esc":
        return False                    # Stop listener → triggers shutdown

    if name == "z":
        capture_requested = True        # Signal main loop to save a screenshot
        return

    pressed_keys.add(name)
    recompute_rc()

def on_release(key):
    name = key_name(key)
    pressed_keys.discard(name)
    recompute_rc()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

print("Connecting to drone…")
drone = Drone()
drone.connect()
drone.streamon()
drone.take_off()
time.sleep(2)   # Let the drone stabilise

print(
    "\n=== Keyboard Controls ===\n"
    "  W / S       – Forward / Backward\n"
    "  A / D       – Strafe Left / Right\n"
    "  ↑ / ↓       – Ascend / Descend\n"
    "  ← / →       – Rotate Left / Right\n"
    "  Z           – Capture screenshot\n"
    "  ESC         – Land & quit\n"
    f"  Screenshots saved to: ./{SCREENSHOT_DIR}/\n"
    "=========================\n"
)

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

try:
    while listener.running:
        # --- RC control (~20 Hz) ---
        drone.send_rc_control(
            rc["left_right"],
            rc["forward_backward"],
            rc["up_down"],
            rc["yaw"],
        )

        # --- Video frame ---
        frame, is_success = drone.get_frame()

        if is_success and frame is not None:
            latest_frame = frame

            # --- Screenshot on Z press ---
            if capture_requested:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                filename = os.path.join(SCREENSHOT_DIR, f"capture_{timestamp}.png")
                cv2.imwrite(filename, frame)
                print(f"[Z] Screenshot saved → {filename}")
                capture_requested = False

            # --- Overlay HUD ---
            display = frame.copy()
            cv2.putText(
                display,
                "Z: Capture | ESC: Land & Quit",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Drone Camera", display)

        # ESC inside the OpenCV window also exits
        if cv2.waitKey(1) & 0xFF == 27:
            break

        time.sleep(0.05)   # ~20 Hz loop

finally:
    print("\nLanding…")
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()
    cv2.destroyAllWindows()
    time.sleep(2)
    print("Done.")