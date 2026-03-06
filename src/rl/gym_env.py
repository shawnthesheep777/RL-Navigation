import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.core.bullet_sim import BulletSim
from src.control.control import Controller
from src.config import WORLD_SIZE
from src.objects.arena import Arena
from src.objects.car import Car

half_size = WORLD_SIZE / 2

# CarEnv inherits from gym.Env
# This means our environment follows the standard RL interface
# so libraries like Stable-Baselines3 can interact with it.
class CarEnv(gym.Env):
    # render=True enables GUI visualization; False runs headless for faster training
    def __init__(self, render=True):
        super().__init__()
        # Physics simulation backend (PyBullet wrapper)
        self.render = render
        self.sim = BulletSim(gui=render)
        self.arena = None
        self.car = None

        # Define the action space. Here we define them as Physical units first
        # Acceleration range: [-5, 5]
        # Steering angle: [-30, 30], which is 0.52(pi / 6)
        self.action_space = spaces.Box(
            low = np.array([-5.0, -0.52]),   # [min_accel, min_steer]

            high = np.array([ 5.0,  0.52]),  # [max_accel, max_steer]
            dtype=np.float32)

        

        # Observation vector:
        # [0] v_forward   : forward speed in vehicle frame (m/s)
        # [1] yaw_rate    : angular velocity around vertical axis (rad/s)
        # [2] alpha       : heading error angle to goal = angle_to_goal − vehicle_yaw
        # [3] dx          : goal relative x-position in world frame (m)
        # [4] dy          : goal relative y-position in world frame (m)
        # [5] d_left/right/up/down      : distance to left/right/up/down arena boundary (m)
        obs_low = np.array([
            -20,        # v_forward ≥ 0 m/s (reverse modeled)
            -5.0,       # yaw_rate min (rad/s), max turning speed clockwise
            -np.pi,     # alpha min (rad), heading error ∈ [-π, π]
            -WORLD_SIZE, -WORLD_SIZE,   # dx, dy min (m), goal position relative to vehicle
            0.0, 0.0, 0.0, 0.0,   # wall distances ≥ 0 m
        ], dtype=np.float32)

        obs_high = np.array([
            20.0,
            5.0,
            np.pi,
            WORLD_SIZE, WORLD_SIZE,
            WORLD_SIZE, WORLD_SIZE, WORLD_SIZE, WORLD_SIZE,
        ], dtype=np.float32)

        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32
        )

    
    def _get_obs(self):
        state = self.car.get_state()

        x = state["x"]
        y = state["y"]
        yaw = state["yaw"]
        v_forward = state["v_forward"]
        yaw_rate = state["yaw_rate"]

        gx, gy = self.arena.get_goal_position()
        dx = gx - x
        dy = gy - y

        angle_to_goal = np.arctan2(dy, dx)
        alpha = angle_to_goal - yaw

        # Wrap angle into [-pi, pi]
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))

        d_left = x + half_size
        d_right = half_size - x
        d_down = y + half_size
        d_up = half_size - y

        obs = np.array([
            v_forward,
            yaw_rate,
            alpha,
            dx,
            dy,
            d_left,
            d_right,
            d_down,
            d_up,
        ], dtype=np.float32)

        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.sim.reset()
        self.arena = Arena(self.sim, world_size=WORLD_SIZE, seed=seed)
        # TODO: Fix hard coded constants
        self.car = Car(self.sim, "src/urdf/realistic_car.urdf", start_pos=[0, 0, 0.2])
        # self.controller = Controller(self.car, 2, 50)

        self.arena.spawn_goal_car("src/urdf/realistic_car.urdf")

        obs = self._get_obs()
        info = {}
        return obs, info
    
    def step(self, action):
        throttle = float(action[0])
        steering = float(action[1])

        self.car.set_steering(steering)
        self.car.set_throttle(throttle)
        self.sim.step()

        obs = self._get_obs()

        reward = 0.0
        terminated = False
        truncated = False
        info = {}

        return obs, reward, terminated, truncated, info