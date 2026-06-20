import cvzone
from cvzone.ColorModule import ColorFinder
from pysimverse import Drone
import cv2
import time

if __name__ == "__main__":
    # Initialize and connect to the drone
    drone = Drone()
    drone.connect()
    drone.streamon()  # Start the video stream
    drone.take_off(takeoff_height=1.5)  # Take off to a height of 1.5 meters

    # Create an instance of the ColorFinder class with trackBar set to True.
    myColorFinder = ColorFinder(trackBar=False) # Set trackBar to True to enable the HSV trackbars for dynamic color detection. Set trackbar to False to use predefined HSV values for color detection.

    # Custom color values for detecting orange.
    # 'hmin', 'smin', 'vmin' are the minimum values for Hue, Saturation, and Value.
    # 'hmax', 'smax', 'vmax' are the maximum values for Hue, Saturation, and Value.
    hsvVals = {'hmin': 10, 'smin': 55, 'vmin': 215, 'hmax': 42, 'smax': 255, 'vmax': 255}

    # Main loop to continuously get frames from the drone's camera.
    while True:
        # Read the current frame from the drone's video stream.
        img, is_success = drone.get_frame()

        if not is_success or img is None:
            print("Failed to get frame from drone, retrying...")
            continue

        # Use the update method from the ColorFinder class to detect the color.
        # It returns the masked color image and a binary mask.
        imgOrange, mask = myColorFinder.update(img, hsvVals)

        # Stack the original image, the masked color image, and the binary mask.
        imgStack = cvzone.stackImages([img, imgOrange, mask], 2, 0.5)

        # Show the stacked images.
        cv2.imshow("Image Stack", imgStack)

        # Break the loop if the 'q' key is pressed.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Land the drone and clean up
    drone.land()
    time.sleep(1)
    cv2.destroyAllWindows()