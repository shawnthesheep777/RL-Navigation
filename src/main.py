import pybullet as p
import time

from src.core.bullet_sim import BulletSim
from src.objects.maze import Maze
from src.objects.car import Car
from src.objects.data import CarDataCollector
# from src.objects.hills import Hills


sim = BulletSim()
maze = Maze(sim)
car = Car(sim, "src/urdf/realistic_car.urdf", [0, 0, .01])
car_data_collector = CarDataCollector(car)

# WASD controls
steer_max = 2
throttle_max = 25

# Main loop
time.sleep(2) # keep this to initialize everything before starting
step_count = 0
try:
    while True:
        keys = p.getKeyboardEvents()
        steer = 0.0
        throttle = 0.0

        if keys.get(ord("a"), 0) & p.KEY_IS_DOWN:
            steer -= steer_max
        if keys.get(ord("d"), 0) & p.KEY_IS_DOWN:
            steer += steer_max
        if keys.get(ord("w"), 0) & p.KEY_IS_DOWN:
            throttle += throttle_max
        if keys.get(ord("s"), 0) & p.KEY_IS_DOWN:
            throttle -= throttle_max

        car.set_steering(steer)
        car.set_throttle(throttle, steer)

        if step_count % 240 == 0:
            car_data_collector.save_car_state()

        sim.step()
        time.sleep(sim.get_time_step())
        step_count += 1
    

except KeyboardInterrupt:
    # car_data_collector.export()
    print("\nShutting down...")

sim.close()
print("Done!")
