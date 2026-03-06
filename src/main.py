import time

from src.core.bullet_sim import BulletSim
from src.objects.arena import Arena
from src.objects.car import Car
from src.objects.data import CarDataCollector
from src.control.control import Controller
from src.sensors.lidar import Lidar
import pybullet as p
# from src.objects.hills import Hills

# Maximum allowable throttle(speed) and rotation
steer_max = 2
throttle_max = 50

#Basic Simulation setting
sim = BulletSim()

#Simulation Scene setting
arena = Arena(sim)

p.resetDebugVisualizerCamera(
    cameraDistance=18,
    cameraYaw=45,
    cameraPitch=-35,
    cameraTargetPosition=[0, 0, 0]
)

car = Car(sim, "src/urdf/realistic_car.urdf", [0, 0, .01])

# Static goal car
arena.spawn_goal_car("src/urdf/realistic_car.urdf")

#Data collection
car_data_collector = CarDataCollector(car)

#Controller
controller = Controller(car,steer_max,throttle_max)

#Sensor 
lidar = Lidar(car.body_id,[0,0,0.15])

# Main loop
time.sleep(2)  # keep this to initialize everything before starting
step_count = 0
was_colliding = False
try:
    while True:

        # Keyboard control on
        controller.control_keyboard()
        
        # Lidar activate on 
        # lidar.ray_activate()

        if step_count % 240 == 0:
            car_data_collector.save_car_state()

        sim.step()
        
        is_colliding = arena.check_collision(car.body_id)
        
        if is_colliding and not was_colliding:
            print("Collision detected")

        was_colliding = is_colliding
        time.sleep(sim.get_time_step())

        step_count += 1

except KeyboardInterrupt:
    # car_data_collector.export()
    # arena.export_obstacles()
    print("\nShutting down...")

sim.close()
print("Done!")
