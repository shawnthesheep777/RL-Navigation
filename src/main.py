import pybullet as p
import time

from src.core.bullet_sim import BulletSim
from src.objects.maze import Maze
from src.objects.car import Car
from src.objects.data import CarDataCollector
from src.control.control import Controller
# from src.objects.hills import Hills

steer_max = 2
throttle_max = 50

sim = BulletSim()
maze = Maze(sim)
car = Car(sim, "src/urdf/realistic_car.urdf", [0, 0, .01])
car_data_collector = CarDataCollector(car)
contorller = Controller(car,steer_max,throttle_max)

# Main loop
time.sleep(2) # keep this to initialize everything before starting
step_count = 0
try:
    while True:

        contorller.control_keyboard()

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
