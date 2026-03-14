import pybullet as p
import math


class Car:
    """Car go vroom."""

    def __init__(self, sim, urdf_path, start_pos, start_orn=None, debug = False):
        # CONSTANTS
        self.WHEELBASE = 0.32
        self.TRACK_WIDTH = 0.3
        self.WHEEL_JOINTS = [
            "front_left_wheel_joint",
            "front_right_wheel_joint",
            "rear_left_wheel_joint",
            "rear_right_wheel_joint",
        ]
        self.debug = debug
        self.sim = sim
        self.body_id = sim.load_urdf("car", urdf_path, start_pos, start_orn)

        self.joint_dict = {}
        self._setup_joints()
        self._setup_friction()

    def _setup_joints(self):
        """Sets up joint mapping from URDF."""
        num_joints = p.getNumJoints(self.body_id)
        if self.debug: 
            print(f"\n=== Realistic Car: {num_joints} joints ===\n")

        for i in range(num_joints):
            info = p.getJointInfo(self.body_id, i)
            joint_name = info[1].decode("utf-8")
            joint_type = info[2]
            self.joint_dict[joint_name] = i

            type_names = {0: "REVOLUTE", 1: "PRISMATIC", 4: "FIXED"}
            if self.debug:   
                print(
                    f"Joint {i}: {joint_name} ({type_names.get(joint_type, 'CONTINUOUS')})"
                )

        if self.debug: print("\n")

        # Disable default motors
        for i in range(num_joints):
            info = p.getJointInfo(self.body_id, i)
            if info[2] != 4:  # Not fixed
                p.setJointMotorControl2(self.body_id, i, p.VELOCITY_CONTROL, force=0)

    def _setup_friction(self):
        """Sets up friction for car."""
        # Ground - high friction
        p.changeDynamics(
            self.sim.plane,
            -1,
            lateralFriction=1.8,
            spinningFriction=0.002,
            rollingFriction=0.001,
            contactStiffness=200000,
            contactDamping=10000,
        )

        # Body - low friction
        p.changeDynamics(self.body_id, -1, lateralFriction=0.3, restitution=0.1)

        for wheel_name in self.WHEEL_JOINTS:
            wheel_idx = self.joint_dict.get(wheel_name)
            if wheel_idx is not None:
                p.changeDynamics(
                    self.body_id,
                    wheel_idx,
                    lateralFriction=2.5,
                    spinningFriction=0.003,
                    rollingFriction=0.01,  # these seem to give an okay amt of traction
                    linearDamping=0.1,  # can be adjusted according to what we want
                    angularDamping=0.1,
                    contactStiffness=250000,
                    contactDamping=12000,
                    restitution=0.2,
                    frictionAnchor=1,
                )

    def calculate_ackermann_angles(self, steering_input):
        """Calculate inner and outer wheel angles for Ackermann steering
        when turning, the inner wheel turns more than the outer wheel

        Args:
            steering_input: desired steering angle (radians)

        Returns:
            (left_angle, right_angle)
        """
        if abs(steering_input) < 0.01:
            return 0.0, 0.0

        wheelbase = self.WHEELBASE
        track_width = self.TRACK_WIDTH

        # Calculate turning radius at center of rear axle
        turning_radius = wheelbase / math.tan(abs(steering_input))

        if steering_input > 0:  # Turning left
            left_angle = math.atan(wheelbase / (turning_radius - track_width / 2))
            right_angle = math.atan(wheelbase / (turning_radius + track_width / 2))
        else:  # Turning right
            right_angle = -math.atan(wheelbase / (turning_radius - track_width / 2))
            left_angle = -math.atan(wheelbase / (turning_radius + track_width / 2))

        return left_angle, right_angle

    def calculate_differential_speeds(self, base_speed, steering_angle):
        """Calculate different speeds for left/right wheels when turning
        when turning, the inner wheel ideally turns slower than the outer wheel

        Args:
            base_speed: desired forward speed
            steering_angle: current steering angle

        Returns:
            (left_speed, right_speed)
        """
        if abs(steering_angle) < 0.01:
            return base_speed*1.8, base_speed*1.8
        #there was an issue that the car actually traveled faster while turning due to the 
        # calculations right below, this is a primative fix

        wheelbase = self.WHEELBASE
        track_width = self.TRACK_WIDTH

        # calculate turning radius
        turning_radius = wheelbase / math.tan(abs(steering_angle))

        if steering_angle > 0:  # Turning left
            left_speed = (
                base_speed * (turning_radius - track_width / 2) / turning_radius
            )
            right_speed = (
                base_speed * (turning_radius + track_width / 2) / turning_radius
            )
        else:  # Turning right
            right_speed = (
                base_speed * (turning_radius - track_width / 2) / turning_radius
            )
            left_speed = (
                base_speed * (turning_radius + track_width / 2) / turning_radius
            )

        return left_speed, right_speed

    def set_steering(self, steering_input):
        """Apply steering to front wheels using Ackermann geometry.
        Args:
            steering_input: Current steering angle (for differential speeds)
        """
        left_angle, right_angle = self.calculate_ackermann_angles(steering_input)

        # Front left wheel steering
        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["front_left_steer_joint"],
            p.POSITION_CONTROL,
            targetPosition=left_angle,
            force=120,
            maxVelocity=5.0,
        )

        # Front right wheel steering
        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["front_right_steer_joint"],
            p.POSITION_CONTROL,
            targetPosition=right_angle,
            force=120,
            maxVelocity=5.0,
        )

    def set_throttle(self, throttle, steering_input=0):
        """Apply throttle to rear wheels.

        Args:
            throttle: Target wheel speed (rad/s)
            steering_input: Current steering angle (for differential speeds)
        """
        steering_input *= 1.25
        left_speed, right_speed = self.calculate_differential_speeds(
            throttle, steering_input
        )

        # Rear wheel drive
        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["rear_left_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=left_speed,
            force=1000,                                     #is 1000 too strong? reduce to 500?
        )

        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["rear_right_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=right_speed,
            force=1000,                                     #is 1000 too strong? reduce to 500?
        )

        # Front wheels free (minimal damping)
        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["front_left_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=0,
            force=0.5,                                      #shouldn't force = 0??
        )

        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["front_right_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=0,
            force=0.5,                                      #shouldn't force = 0??
        )

    def get_steering_angles(self, steering_input):
        """Return calculated Ackermann angles for given steering input.

        Args:
            steering_input: desired steering angle (radians)

        Returns:
            (left_angle, right_angle) in radians
        """
        return self.calculate_ackermann_angles(steering_input)

    def get_wheel_speeds(self, throttle, steering_input):
        """Return calculated wheel speeds for given throttle and steering.

        Args:
            throttle: desired wheel speed
            steering_input: current steering angle

        Returns:
            (left_speed, right_speed)
        """
        return self.calculate_differential_speeds(throttle, steering_input)
