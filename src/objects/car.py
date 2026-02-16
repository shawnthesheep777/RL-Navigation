import pybullet as p
import math


class Car:
    """Car go vroom."""

    def __init__(self, sim, urdf_path, start_pos):
        # CONSTANTS
        self.WHEELBASE = 0.36
        self.TRACK_WIDTH = 0.3
        self.WHEEL_JOINTS = [
            "front_left_wheel_joint",
            "front_right_wheel_joint",
            "rear_left_wheel_joint",
            "rear_right_wheel_joint",
        ]

        self.sim = sim
        self.body_id = sim.load_urdf("car", urdf_path, start_pos)

        self.joint_dict = {}
        self._setup_joints()
        self._setup_friction()
        self._setup_suspension()

    def _setup_joints(self):
        """Sets up joint mapping from URDF."""
        num_joints = p.getNumJoints(self.body_id)
        print(f"\n=== Realistic Car: {num_joints} joints ===\n")

        for i in range(num_joints):
            info = p.getJointInfo(self.body_id, i)
            joint_name = info[1].decode("utf-8")
            joint_type = info[2]
            self.joint_dict[joint_name] = i

            type_names = {0: "REVOLUTE", 1: "PRISMATIC", 4: "FIXED"}
            print(
                f"Joint {i}: {joint_name} ({type_names.get(joint_type, 'CONTINUOUS')})"
            )

        print("\n")

        # Disable default motors (except suspension springs)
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
                    contactStiffness=50000,
                    contactDamping=2000,
                    restitution=0.2,
                    frictionAnchor=1,
                )

    def _setup_suspension(self):
        """Sets up suspension for sim."""
        suspension_joints = [
            "front_left_suspension_joint",
            "front_right_suspension_joint",
            "rear_left_suspension_joint",
            "rear_right_suspension_joint",
        ]

        spring_stiffness = 5000.0  # N/m
        spring_rest_position = 0.0  # Neutral position

        for susp_name in suspension_joints:
            susp_idx = self.joint_dict.get(susp_name)
            if susp_idx is not None:
                # Enable position control to simulate spring
                p.setJointMotorControl2(
                    self.body_id,
                    susp_idx,
                    p.POSITION_CONTROL,
                    targetPosition=spring_rest_position,
                    force=spring_stiffness,
                    positionGain=0.05,  # Spring constant
                    velocityGain=1.0,  # Damping
                )

    def calculate_ackermann_angles(self, steering_input):
        """Calculate inner and outer wheel angles for Ackermann steering
        when turning, the inner wheel turns more than the outer wheel

        Args:
            steering_input: desired steering angle (radians)

        Returns:
            (left_angle, right_angle)
        """
        if abs(steering_input) < 0.001:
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
        if abs(steering_angle) < 0.001:
            return base_speed, base_speed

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
            force=100,
            maxVelocity=3.0,
        )

        # Front right wheel steering
        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["front_right_steer_joint"],
            p.POSITION_CONTROL,
            targetPosition=right_angle,
            force=100,
            maxVelocity=3.0,
        )

    def set_throttle(self, throttle, steering_input=0):
        """Apply throttle to rear wheels.

        Args:
            throttle: Target wheel speed (rad/s)
            steering_input: Current steering angle (for differential speeds)
        """
        left_speed, right_speed = self.calculate_differential_speeds(
            throttle, steering_input
        )

        # Rear wheel drive
        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["rear_left_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=left_speed,
            force=1000,
        )

        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["rear_right_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=right_speed,
            force=1000,
        )

        # Front wheels free (minimal damping)
        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["front_left_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=0,
            force=0.5,
        )

        p.setJointMotorControl2(
            self.body_id,
            self.joint_dict["front_right_wheel_joint"],
            p.VELOCITY_CONTROL,
            targetVelocity=0,
            force=0.5,
        )





    def set_brake(self, brake_force):
        """Apply brakes to all wheels.

        Args:
            brake_force: Braking force to apply (0 to 1000)
        """
        for wheel_name in self.WHEEL_JOINTS:
            wheel_idx = self.joint_dict.get(wheel_name)
            if wheel_idx is not None:
                p.setJointMotorControl2(
                    self.body_id,
                    wheel_idx,
                    p.VELOCITY_CONTROL,
                    targetVelocity=0,
                    force=brake_force,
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
