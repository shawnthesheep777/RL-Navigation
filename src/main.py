import time

from src.core.bullet_sim import BulletSim
from src.objects.arena import Arena
from src.objects.car import Car
from src.objects.data import CarDataCollector
from src.control.control import Controller
# from src.objects.hills import hills

steer_max = 2
throttle_max = 50

sim = BulletSim()
arena = Arena(sim)
car = Car(sim, "src/urdf/realistic_car.urdf", [0, 0, 0.01])
car_data_collector = CarDataCollector(car)
contorller = Controller(car, steer_max, throttle_max)

# Main loop
time.sleep(2)  # keep this to initialize everything before starting
step_count = 0
was_colliding = False
try:
    while True:
        contorller.control_keyboard()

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
    print("\nShutting down...")

sim.close()
print("Done!")
