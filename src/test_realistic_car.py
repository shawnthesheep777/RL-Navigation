import pybullet as p
import pybullet_data
import time
import math

# Connect
p.connect(p.GUI)
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)

# Advanced physics settings
p.setPhysicsEngineParameter(
    fixedTimeStep=1./240.,
    numSolverIterations=100,  # High for accurate suspension
    numSubSteps=4,
    contactBreakingThreshold=0.001,
    enableConeFriction=True,
    constraintSolverType=p.CONSTRAINT_SOLVER_LCP_SI,
    globalCFM=0.00001
)

# Load environment
plane = p.loadURDF("plane.urdf")
car = p.loadURDF("src/urdf/realistic_car.urdf", [0, 0, 0.3])

# Get joint information
num_joints = p.getNumJoints(car)
print(f"\n=== Realistic Car: {num_joints} joints ===\n")

joint_dict = {}
for i in range(num_joints):
    info = p.getJointInfo(car, i)
    joint_name = info[1].decode('utf-8')
    joint_type = info[2]
    joint_dict[joint_name] = i
    
    type_names = {0: "REVOLUTE", 1: "PRISMATIC", 4: "FIXED"}
    print(f"Joint {i}: {joint_name} ({type_names.get(joint_type, 'CONTINUOUS')})")

print("\n")

# Disable default motors (except suspension springs)
for i in range(num_joints):
    info = p.getJointInfo(car, i)
    if info[2] != 4:  # Not fixed
        p.setJointMotorControl2(car, i, p.VELOCITY_CONTROL, force=0)

#  Friction Model =====================

# Ground - high friction
p.changeDynamics(plane, -1,
                lateralFriction=1.8,
                spinningFriction=0.002,
                rollingFriction=0.001)

# Body - low friction
p.changeDynamics(car, -1,
                lateralFriction=0.3,
                restitution=0.1)

# Wheels - tire-like friction
wheel_joints = [
    'front_left_wheel_joint',
    'front_right_wheel_joint',
    'rear_left_wheel_joint',
    'rear_right_wheel_joint'
]

for wheel_name in wheel_joints:
    wheel_idx = joint_dict.get(wheel_name)
    if wheel_idx is not None:
        p.changeDynamics(car, wheel_idx,
                        lateralFriction=2.5,
                        spinningFriction=0.003,
                        rollingFriction=0.005,     # these seem to give an okay amt of traction
                        linearDamping=0.1,         # can be adjusted according to what we want
                        angularDamping=0.1,
                        contactStiffness=50000,
                        contactDamping=2000,
                        restitution=0.2,
                        frictionAnchor=1)

# ========== SUSPENSION SPRINGS ==========

# Add spring forces to suspension joints
suspension_joints = [
    'front_left_suspension_joint',
    'front_right_suspension_joint',
    'rear_left_suspension_joint',
    'rear_right_suspension_joint'
]

spring_stiffness = 5000.0  # N/m
spring_rest_position = 0.0  # Neutral position

for susp_name in suspension_joints:
    susp_idx = joint_dict.get(susp_name)
    if susp_idx is not None:
        # Enable position control to simulate spring
        p.setJointMotorControl2(
            car,
            susp_idx,
            p.POSITION_CONTROL,
            targetPosition=spring_rest_position,
            force=spring_stiffness,
            positionGain=0.05,  # Spring constant
            velocityGain=1.0    # Damping
        )

# ========== CONTROL PARAMETERS ==========

# Car dimensions for Ackermann
WHEELBASE = 0.36  # distance between front and rear axles
TRACK_WIDTH = 0.3  # distance between left and right wheels

def calculate_ackermann_angles(steering_input):
    """
    Calculate inner and outer wheel angles for Ackermann steering
    when turning, the inner wheel turns more than the outer wheel
    steering_input: desired steering angle (radians)
    Returns: (left_angle, right_angle)
    """
    if abs(steering_input) < 0.001:
        return 0.0, 0.0
    
    # Calculate turning radius at center of rear axle
    turning_radius = WHEELBASE / math.tan(abs(steering_input))
    
    if steering_input > 0:  # Turning left
        left_angle = math.atan(WHEELBASE / (turning_radius - TRACK_WIDTH/2))
        right_angle = math.atan(WHEELBASE / (turning_radius + TRACK_WIDTH/2))
    else:  # Turning right
        right_angle = -math.atan(WHEELBASE / (turning_radius - TRACK_WIDTH/2))
        left_angle = -math.atan(WHEELBASE / (turning_radius + TRACK_WIDTH/2))
    
    return left_angle, right_angle

def calculate_differential_speeds(base_speed, steering_angle):
    """
    Calculate different speeds for left/right wheels when turning
    when turning, the inner wheel ideally turns slower than the outer wheel
    base_speed: desired forward speed
    steering_angle: current steering angle
    Returns: (left_speed, right_speed)
    """
    if abs(steering_angle) < 0.001:
        return base_speed, base_speed
    
    # calculate turning radius
    turning_radius = WHEELBASE / math.tan(abs(steering_angle))
    
    if steering_angle > 0:  # Turning left
        left_speed = base_speed * (turning_radius - TRACK_WIDTH/2) / turning_radius
        right_speed = base_speed * (turning_radius + TRACK_WIDTH/2) / turning_radius
    else:  # Turning right
        right_speed = base_speed * (turning_radius - TRACK_WIDTH/2) / turning_radius
        left_speed = base_speed * (turning_radius + TRACK_WIDTH/2) / turning_radius
    
    return left_speed, right_speed

# sliders
steer_slider = p.addUserDebugParameter("Steering Input", -0.5, 0.5, 0)
speed_slider = p.addUserDebugParameter("Throttle", -25, 25, 0)
brake_slider = p.addUserDebugParameter("Brake Force", 0, 1000, 0)


# Main loop
step_count = 0
try:
    while True:
        # controls are throttle (wheel speed), brakes (all wheels for now), and steer input 
        #   (angle of individual wheels will depend on calculations but steer should just be one input
        steer_input = p.readUserDebugParameter(steer_slider)
        throttle = p.readUserDebugParameter(speed_slider)
        brake_force = p.readUserDebugParameter(brake_slider)
        
        # ackerman steering: bc you cant have the same angle on both front wheels when turning
        left_angle, right_angle = calculate_ackermann_angles(steer_input)
        
        p.setJointMotorControl2(
            car,
            joint_dict['front_left_steer_joint'],
            p.POSITION_CONTROL,
            targetPosition=left_angle,
            force=100,
            maxVelocity=3.0
        )
        
        p.setJointMotorControl2(
            car,
            joint_dict['front_right_steer_joint'],
            p.POSITION_CONTROL,
            targetPosition=right_angle,
            force=100,
            maxVelocity=3.0
        )
        
        # differential drive: car wheels go different speeds on each side apparently
        left_speed, right_speed = calculate_differential_speeds(throttle, steer_input)
        
        if brake_force > 10:
            # brakes apply to all wheels (idk what is ideal)
            for wheel_name in wheel_joints:
                p.setJointMotorControl2(
                    car,
                    joint_dict[wheel_name],
                    p.VELOCITY_CONTROL,
                    targetVelocity=0,
                    force=brake_force
                )
        else:
            # rear wheel drive
            p.setJointMotorControl2(
                car,
                joint_dict['rear_left_wheel_joint'],
                p.VELOCITY_CONTROL,
                targetVelocity=left_speed,
                force=1000
            )
            
            p.setJointMotorControl2(
                car,
                joint_dict['rear_right_wheel_joint'],
                p.VELOCITY_CONTROL,
                targetVelocity=right_speed,
                force=1000
            )
            
            # Front wheels free (or minimal damping)
            p.setJointMotorControl2(
                car,
                joint_dict['front_left_wheel_joint'],
                p.VELOCITY_CONTROL,
                targetVelocity=0,
                force=0.5 
            )
            
            p.setJointMotorControl2(
                car,
                joint_dict['front_right_wheel_joint'],
                p.VELOCITY_CONTROL,
                targetVelocity=0,
                force=0.5
            )
        
        # debug output every 2 seconds
        if step_count % 480 == 0:
            pos, orn = p.getBasePositionAndOrientation(car)
            vel, ang_vel = p.getBaseVelocity(car)
            speed_mps = math.sqrt(vel[0]**2 + vel[1]**2)
            
            print(f"Pos: ({pos[0]:.2f}, {pos[1]:.2f}) | "
                  f"Speed: {speed_mps:.2f} m/s | "
                  f"Steer: L={math.degrees(left_angle):.1f}° R={math.degrees(right_angle):.1f}° | "
                  f"Wheel speeds: L={left_speed:.1f} R={right_speed:.1f}")
        
        p.stepSimulation()
        time.sleep(1./240.)
        step_count += 1
        
except KeyboardInterrupt:
    print("\nShutting down...")

p.disconnect()
print("Done!")