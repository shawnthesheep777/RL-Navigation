import time

from src.core.bullet_sim import BulletSim
from src.objects.arena import Arena
from src.objects.car import Car
from src.objects.data import CarDataCollector
from src.control.control import Controller
from src.sensors.fast_lidar import Lidar
# from src.objects.hills import Hills

# Maximum allowable throttle(speed) and rotation
steer_max = 2
throttle_max = 70   # adj from 50 to 70 

#Basic Simulation setting
sim = BulletSim()

#Simulation Scene setting
arena = Arena(sim)

car = Car(sim, "src/urdf/realistic_car.urdf", [0, 0, .01])

#Data collection
car_data_collector = CarDataCollector(car)

#Controller
contorller = Controller(car,steer_max,throttle_max)

#Sensor 
lidar = Lidar(body_id=car.body_id,gui = True)

# Main loop
time.sleep(2)  # keep this to initialize everything before starting
step_count = 0
was_colliding = False


try:
    while True:


        # Keyboard control on
        contorller.control_keyboard()
        
        # Lidar activate on 
        distance,obstacle = lidar.scan()
        #if step_count % 100 == 0:
        #    print(obstacle)
        
        


        if step_count % 240 == 0:
            car_data_collector.save_car_state()

        sim.step()
        
        is_colliding = arena.check_collision(car.body_id)
        
        if is_colliding and not was_colliding:
            print("Collision detected")

        was_colliding = is_colliding
        time.sleep(sim.get_time_step())

        step_count += 1

        #step_count += 1

except KeyboardInterrupt:
    # car_data_collector.export()
    # arena.export_obstacles()
    print("\nShutting down...")

sim.close()
print("Done!")
