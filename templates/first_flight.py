from pysimverse import Drone
import time

drone = Drone()
drone.connect()
drone.take_off()

# drone.move_up(20)
# time.sleep(2)
# drone.move_down(30)
# time.sleep(2)

# drone.move_left(20)
# time.sleep(2)
# drone.move_right(30)
# time.sleep(2)

# drone.move_forward(80)
# time.sleep(2)
# drone.move_backward(50)
# time.sleep(2)

# drone.rotate(90) # clockwise
# drone.rotate(-90) # counterclockwise

drone.set_speed(50)
drone.move_forward(100)

# time.sleep(5)
drone.land()
time.sleep(1)