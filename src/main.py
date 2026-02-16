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

# Sliders
steer_slider = p.addUserDebugParameter("Steering Input", -0.5, 0.5, 0)
speed_slider = p.addUserDebugParameter("Throttle", -150, 150, 0)

# Main loop
time.sleep(10) # keep this to initialize everything before starting
step_count = 0
try:
    while True:
        steer = p.readUserDebugParameter(steer_slider)
        throttle = p.readUserDebugParameter(speed_slider)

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