from pysimverse import Drone
import time
import cv2

drone = Drone()
drone.connect()
drone.streamon()  # Start the video stream
drone.take_off()

while True:
    frame, is_success = drone.get_frame()  # Get the latest video frame
    # Process the frame (e.g., display it, save it, etc.)
    # For example, to display the frame using OpenCV:
    import cv2
    cv2.imshow("Drone Camera", frame)
    cv2.waitKey(1)  # Wait for a key press (adjust as needed)
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break

drone.set_speed(50)
drone.move_forward(100)

drone.land()
time.sleep(1)