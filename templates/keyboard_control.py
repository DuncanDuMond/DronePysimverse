from pysimverse import Drone
from pynput import keyboard
import time

# --- Flight parameters ---
SPEED = 50       # Movement speed (0-100)
YAW_SPEED = 5    # Rotation speed (0-100)

# --- RC state ---
rc = {
    "left_right": 0,
    "forward_backward": 0,
    "up_down": 0,
    "yaw": 0,
}

# Track which keys are currently held down
pressed_keys = set()

KEY_MAP = {
    "w":             ("forward_backward", +SPEED),   # Forward
    "s":             ("forward_backward", -SPEED),   # Backward
    "a":             ("left_right",       -SPEED),   # Strafe left
    "d":             ("left_right",       +SPEED),   # Strafe right
    "Key.up":        ("up_down",          +SPEED),   # Ascend
    "Key.down":      ("up_down",          -SPEED),   # Descend
    "Key.left":      ("yaw",              -YAW_SPEED),  # Rotate left
    "Key.right":     ("yaw",              +YAW_SPEED),  # Rotate right
}

def key_name(key):
    """Normalise a pynput key to a string we can look up in KEY_MAP."""
    try:
        return key.char   # regular character key
    except AttributeError:
        return str(key)   # special key, e.g. 'Key.up'

def recompute_rc():
    """Recalculate RC values from the current set of held keys."""
    new_rc = {"left_right": 0, "forward_backward": 0, "up_down": 0, "yaw": 0}
    for k in pressed_keys:
        if k in KEY_MAP:
            axis, value = KEY_MAP[k]
            new_rc[axis] += value
    # Clamp to [-100, 100]
    for axis in new_rc:
        new_rc[axis] = max(-100, min(100, new_rc[axis]))
    rc.update(new_rc)

def on_press(key):
    name = key_name(key)
    if name == "Key.esc":
        return False          # Stop listener → triggers shutdown
    pressed_keys.add(name)
    recompute_rc()

def on_release(key):
    name = key_name(key)
    pressed_keys.discard(name)
    recompute_rc()

# --- Main ---
print("Connecting to drone…")
drone = Drone()
drone.connect()
drone.take_off()
time.sleep(2)   # Let the drone stabilise after take-off

print(
    "\n=== Keyboard Controls ===\n"
    "  W / S       – Forward / Backward\n"
    "  A / D       – Strafe Left / Right\n"
    "  ↑ / ↓       – Ascend / Descend\n"
    "  ← / →       – Rotate Left / Right\n"
    "  ESC         – Land & quit\n"
    "=========================\n"
)

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

try:
    while listener.running:
        drone.send_rc_control(
            rc["left_right"],
            rc["forward_backward"],
            rc["up_down"],
            rc["yaw"],
        )
        time.sleep(0.05)   # ~20 Hz control loop
finally:
    print("\nLanding…")
    drone.send_rc_control(0, 0, 0, 0)   # Stop all movement first
    drone.land()
    time.sleep(2)
    print("Done.")