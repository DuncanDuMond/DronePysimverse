from pysimverse import Drone
import time

drone = Drone()
drone.connect()
drone.take_off()

# Move to the Target One
drone.move_forward(300)
drone.move_left(240)

# Move to the Target Two
drone.move_backward(120)
drone.move_right(400)

# Drop the drop but do not land yet
drone.move_down(50)

# Move to the Target Two
drone.move_right(100)

drone.land()
time.sleep(1)