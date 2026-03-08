import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.core.bullet_sim import BulletSim
from src.objects.arena import Arena
from src.objects.car import Car
from src.sensors.lidar import Lidar

import pybullet as p


class CarEnv(gym.Env):

    def __init__(self, num_random_walls=15):
        super().__init__()
        """
        Wrapper Environment conforming to the OpenAI Gymnasium Standards 
        """

        # simulation objects
        self.sim = BulletSim(gui=False)
        self.arena = Arena(self.sim, num_random_walls=self.num_random_walls)
        self.car = Car(self.sim, "src/urdf/realistic_car.urdf", [0,0,0.01])         #need to change this to randomize initial position/heading
        self.lidar = Lidar(self.car.body_id, [0,0,0.15])
        
        # general parameters
        self.steer_max = .6                                     #in rad, from urdf
        self.throttle_max = 50                                  #arbitrary -- change later?
        self.current_steer = None
        self.current_throttle = None
        self.goal = None
        self.num_random_walls = num_random_walls
        self.num_walls = 4 + self.num_random_walls              #the 4 comes from the boundary walls
        self.obs_dim = 8 + 4 * self.num_walls + 2               #8 is the car state stuff, and 2 is the goal position

        # ACTION SPACE
        # steer, throttle
        self.action_space = spaces.Box(
            low=np.array([-1, -1]),
            high=np.array([1, 1]),
            dtype=np.float32
        )

        # OBSERVATION SPACE
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32
        )
        
        
        
    ##################################################################################
        
    def reset(self, seed=None, options=None):
        """
        Reset method to be called at the start of every episode
        
        
        """
        super().reset(seed=seed)

        self.sim.reset()

        self.arena = Arena(self.sim, num_random_walls=self.num_random_walls)
        self.car = Car(self.sim, "src/urdf/realistic_car.urdf", [0,0,0.01])     #we need to fix this so that the car is spawned randomly (pos/head)...
        self.lidar = Lidar(self.car.body_id,[0,0,0.15])

        self.goal = self.arena.generate_goal()                                  #change this so the goal is a spawned car...
        self.arena.create_goal_marker(self.goal)

        self.step_count = 0
        
        obs = self._get_obs()

        return obs, {}
    
    ###################################################################################3
    
    
    def step(self, action):

        steer = action[0] * self.steer_max
        throttle = action[1] * self.throttle_max
        self.current_steer = steer
        self.current_throttle = throttle

        self.car.set_steering(steer)
        self.car.set_throttle(throttle, steer)

        self.sim.step()

        obs = self._get_obs()

        reward = self._compute_reward()

        terminated = self._check_collision()

        truncated = False

        info = {}

        return obs, reward, terminated, truncated, info
    
    #####################################################################################
    
    
    def render(self):

        pass
    
    
    #####################################################################################
    
    
    def close(self):

        self.sim.close()
    
    
    #####################################################################################
    #####################################################################################
    #####################################################################################
    
    
    def _get_obs(self):
        
        
        """
        returns observation:
        
        """

        #need to modify this method to utilize a distance to goal feature
        
        # CAR STATE
        pos, orn = p.getBasePositionAndOrientation(self.car.body_id)
        vel, ang_vel = p.getBaseVelocity(self.car.body_id)

        x, y, _ = pos
        yaw = p.getEulerFromQuaternion(orn)[2]

        vx, vy, _ = vel
        yaw_rate = ang_vel[2]

        steering = self.current_steer
        throttle = self.current_throttle

        car_state = np.array([
            x, y, yaw,
            vx, vy,
            yaw_rate,
            steering,
            throttle
        ])

        # WALL DATA
        walls = []

        for wall in self.arena.wall_segments:
            walls.extend([
                wall["start_x"],
                wall["start_y"],
                wall["end_x"],
                wall["end_y"]
            ])

        walls = np.array(walls)

        return np.concatenate([car_state, walls, self.goal]).astype(np.float32)
    
    
    #####################################################################################
    
    def _compute_reward(self):
                
        pos, _ = p.getBasePositionAndOrientation(self.car.body_id)

        car_xy = np.array(pos[:2])

        dist = np.linalg.norm(car_xy - self.goal)

        reward = -dist * 0.1

        if dist < 0.75:
            reward += 100

        if self.arena.check_collision(self.car.body_id):
            reward -= 100

        return reward
    
    
    #####################################################################################
    
    
    def _check_collision(self):

        return self.arena.check_collision(self.car.body_id)
    
    
    #####################################################################################
    
    def _check_termination(self):

        pos, _ = p.getBasePositionAndOrientation(self.car.body_id)

        car_xy = np.array(pos[:2])

        if np.linalg.norm(car_xy - self.goal) < 0.75:
            return True

        if self.arena.check_collision(self.car.body_id):
            return True

        if self.step_count > 2000:
            return True

        return False
    
    ######################################################################################
    