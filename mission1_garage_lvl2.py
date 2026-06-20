from pysimverse import Drone
import time

drone = Drone()
drone.connect()
drone.take_off()

# Move to the Target One
drone.move_forward(50)
drone.move_left(240)

# Move to the Target Two
drone.move_forward(100)
drone.move_right(240)

#Move to the Target Three
drone.move_forward(100)
drone.move_right(250)

drone.land()
time.sleep(1)