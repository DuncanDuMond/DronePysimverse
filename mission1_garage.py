from pysimverse import Drone
import time

drone = Drone()
drone.connect()
drone.take_off()

drone.move_forward(200)
drone.move_right(240)
# drone.move_forward(200)

drone.land()
time.sleep(1)