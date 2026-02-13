from src.core.bullet_sim import BulletSim
from src.objects.car import Car
import pybullet as p
import time
import math

sim = BulletSim()
car = Car(sim, "src/urdf/realistic_car.urdf", [0, 0, 0.3])

# Sliders
steer_slider = p.addUserDebugParameter("Steering Input", -0.5, 0.5, 0)
speed_slider = p.addUserDebugParameter("Throttle", -50, 50, 0)
brake_slider = p.addUserDebugParameter("Brake Force", 0, 1000, 0)

# Main loop
time.sleep(1) # keep this to initialize everything before starting
step_count = 0
try:
    while True:
        steer = p.readUserDebugParameter(steer_slider)
        throttle = p.readUserDebugParameter(speed_slider)
        brake_force = p.readUserDebugParameter(brake_slider)

        car.set_steering(steer)
        if brake_force > 10:
            car.set_brake(brake_force)
        else:
            car.set_throttle(throttle, steer)

        # debug output every 2 seconds
        if step_count % 480 == 0:
            pos, orn = p.getBasePositionAndOrientation(car.car)
            vel, ang_vel = p.getBaseVelocity(car.car)
            speed_mps = math.sqrt(vel[0] ** 2 + vel[1] ** 2)

            left_angle, right_angle = car.get_steering_angles(steer)
            left_speed, right_speed = car.get_wheel_speeds(throttle, steer)

            print(
                f"Pos: ({pos[0]:.2f}, {pos[1]:.2f}) | "
                f"Speed: {speed_mps:.2f} m/s | "
                f"Steer: L={math.degrees(left_angle):.1f}° R={math.degrees(right_angle):.1f}° | "
                f"Wheel speeds: L={left_speed:.1f} R={right_speed:.1f}"
            )

        sim.step()
        time.sleep(sim.get_time_step())
        step_count += 1

except KeyboardInterrupt:
    print("\nShutting down...")

sim.close()
print("Done!")