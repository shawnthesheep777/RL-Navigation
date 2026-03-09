import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.core.bullet_sim import BulletSim
from src.objects.arena import Arena
from src.objects.car import Car
#from src.sensors.lidar import Lidar
#from src.sensors.ben_lidar import Lidar
from src.sensors.fast_lidar import Lidar

import pybullet as p

from src.enums import Termination


class CarEnv(gym.Env):
    """"Gymnasium environment for training a car navigation policy in PyBullet.

    The environment simulates a car driving in an arena with boundary and
    randomly generated walls. The agent controls steering and throttle and
    receives observations consisting of vehicle state, wall geometry, and
    the goal location.
    """
    def __init__(self, num_random_walls=15, steps_max = 1000, gui=False):
        """Initialize the simulation environment.

        Args:
            num_random_walls (int): Number of randomly generated walls
                added to the arena in addition to the boundary walls.
        """
        super().__init__()
        
        # general parameters
        self.steer_max = .6                                     # in rad, from urdf
        self.throttle_max = 50                                  # arbitrary -- change later?
        self.current_steer = 0.0
        self.current_throttle = 0.0
        self.num_random_walls = num_random_walls
        self.num_walls = 4 + self.num_random_walls              # the 4 comes from the boundary walls
        self.steps_max = steps_max
        self.car_urdf = "src/urdf/realistic_car.urdf"
        self.lidar_beams = 36
        self.lidar_dist = 25
        self.obs_dim = self.lidar_beams + 7                     # +7 is the car state stuff, goal position, min_lidar
        self.gui = gui
        self.step_penalty = 0.01
        self.progress_weight = 5
        self.action_repeat = 12
        
        # simulation objects
        self.sim = BulletSim(gui=self.gui)
        self.arena = None
        self.car = None
        self.goal_car = None
        self.lidar = None

        # ACTION SPACE
        # steer, throttle
        self.action_space = spaces.Box(
            low=np.array([-1, -1]),
            high=np.array([1, 1]),
            dtype=np.float32
        )

        # OBSERVATION SPACE
        self.observation_space = spaces.Box(
            low=-1,
            high=1,
            shape=(self.obs_dim,),
            dtype=np.float32
        )
        
        
        
    ##################################################################################
        
    def reset(self, seed=None, options=None):
        """Reset the environment at the start of an episode.

        This reloads the simulation, regenerates the arena and goal location,
        and spawns the vehicle at its initial position.

        Returns:
            tuple:
                observation (np.ndarray): Initial observation vector.
                info (dict): Additional environment metadata.
        """
        super().reset(seed=seed)

        self.sim.reset()
        self.current_steer = 0.0
        self.current_throttle = 0.0

        #create arena and spawn cars                           # should i make this separate function(s) for readability?
        tries = 0
        while True:
            if tries >= 20: raise RuntimeError("Environment reset failed after 20 attempts.")
            tries += 1
            self.arena = Arena(self.sim, num_random_walls=self.num_random_walls)
            try:
                # spawn agent
                pos_agent, orn_agent = self._sample_spawn_pose()
                # spawn goal car
                while True:
                    pos_goal, orn_goal = self._sample_spawn_pose()

                    agent_xy = np.array(pos_agent[:2])
                    goal_xy = np.array(pos_goal[:2])

                    if np.linalg.norm(agent_xy - goal_xy) > 3.0:
                        break
                break
            except RuntimeError:
                print("Arena too crowded, regenerating...")
        self.car = Car(self.sim, self.car_urdf, pos_agent, orn_agent)
        self.goal_car = Car(self.sim, self.car_urdf, pos_goal, orn_goal)
        self.lidar = Lidar(
            self.car.body_id, 
            num_beams=self.lidar_beams, 
            max_distance=self.lidar_dist,
            gui = self.gui
        )

        self.step_count = 0
        
        # calculate intitial distance to goal
        pos, _ = p.getBasePositionAndOrientation(self.car.body_id)
        car_xy = np.array(pos[:2])
        goal_pos, _ = p.getBasePositionAndOrientation(self.goal_car.body_id)
        goal_xy = np.array(goal_pos[:2])
        self.prev_goal_dist = np.linalg.norm(car_xy - goal_xy)
        
        obs = self._get_obs()

        return obs, {}
    
    ###################################################################################3
    
    
    def step(self, action):
        """Advance the simulation by one timestep.

        The agent action controls steering and throttle, which are applied
        to the car before stepping the physics simulation.

        Args:
            action (np.ndarray): Normalized action vector
                [steer, throttle] in range [-1, 1].

        Returns:
            tuple:
                observation (np.ndarray): Updated environment observation.
                reward (float): Reward for this timestep.
                terminated (bool): True if the episode ended due to success or collision.
                truncated (bool): True if the episode ended due to a time limit.
                info (dict): Additional diagnostic information.
        """
        self.step_count += 1
        
        steer = action[0] * self.steer_max
        throttle = action[1] * self.throttle_max
        self.current_steer = steer
        self.current_throttle = throttle

        for _ in range(self.action_repeat):                     # run multiple physics steps per policy execution -- time saver 
            self.car.set_steering(steer)
            self.car.set_throttle(throttle, steer)
            self.sim.step()
        
        obs = self._get_obs()
        termination = self._check_termination()
        
        terminated = termination in (
            Termination.GOAL_REACHED,
            Termination.COLLISION
        )
        
        truncated = (termination == Termination.TIME_LIMIT)
        
        reward = self._compute_reward(termination)

        info = {"termination_reason": termination.name}

        return obs, reward, terminated, truncated, info
    
    #####################################################################################
    
    
    def render(self):
        """Render the environment.

        Currently unused since PyBullet GUI rendering is handled by BulletSim.
        """
        pass
    
    
    #####################################################################################
    
    
    def close(self):
        """Shut down the simulation and release PyBullet resources."""
        self.sim.close()
    
    
    #####################################################################################
    #####################################################################################
    #####################################################################################
    
    
    def _get_obs(self):
        
        """Construct the observation vector for the agent.

        The observation contains:
        - lidar beam distances
        - distance to goal, heading angle difference to goal
        - forward velocity of car in its frame
        - yaw rate of car
        - steering angle
        - throttle value

        Returns:
            np.ndarray: Flattened observation vector of size `obs_dim`.
        """
       
        MAX_DISTANCE = np.sqrt(2) * self.arena.world_size
        MAX_SPEED = 10.0                                    # technically not true, but close enough
        MAX_YAW_RATE = 5.0                                  # technically not true, but close enough
        
        # CAR STATE
        pos, orn = p.getBasePositionAndOrientation(self.car.body_id)
        vel, ang_vel = p.getBaseVelocity(self.car.body_id)

        yaw = p.getEulerFromQuaternion(orn)[2]

        vx, vy, _ = vel
        yaw_rate = ang_vel[2]
        forward_vel = np.cos(yaw) * vx + np.sin(yaw) * vy            # forward velocity in car frame

        forward_vel = np.clip(forward_vel / MAX_SPEED, -1, 1)
        yaw_rate = np.clip(yaw_rate / MAX_YAW_RATE, -1, 1)
        steering = self.current_steer / self.steer_max
        throttle = self.current_throttle / self.throttle_max

        # GOAL CAR state
        goal_pos, _ = p.getBasePositionAndOrientation(self.goal_car.body_id)
        dx = goal_pos[0] - pos[0]
        dy = goal_pos[1] - pos[1]
        goal_dist = np.sqrt(dx**2 + dy**2)
        goal_angle = np.arctan2(dy, dx) - yaw
        goal_angle = np.arctan2(np.sin(goal_angle), np.cos(goal_angle))
        
        goal_dist = np.clip(goal_dist / MAX_DISTANCE, 0, 1)
        goal_angle = goal_angle / np.pi
        
        # lidar state
        lidar = self.lidar.scan()
        min_lidar = np.min(lidar)
        
        obs = np.concatenate([
            lidar,
            [min_lidar],
            [goal_dist],
            [goal_angle],
            [forward_vel],
            [yaw_rate],
            [steering],
            [throttle]
        ])

        return obs.astype(np.float32)
    
    
    #####################################################################################
    
    def _compute_reward(self, termination):
        
        """Compute the reward based on distance to the goal and collisions.

        Returns:
            float: Reward for the current timestep.
        """
        
        pos, _ = p.getBasePositionAndOrientation(self.car.body_id)
        car_xy = np.array(pos[:2])
        
        goal_pos, _ = p.getBasePositionAndOrientation(self.goal_car.body_id)
        goal_xy = np.array(goal_pos[:2])

        dist = np.linalg.norm(car_xy - goal_xy)
        progress =  self.prev_goal_dist - dist
        progress = np.clip(progress, -1, 1)                 # prevents explosions if the car teleports
        reward = progress * self.progress_weight
        self.prev_goal_dist = dist    
        
        reward -= self.step_penalty

        if termination == Termination.GOAL_REACHED:
            reward += 100

        if termination == Termination.COLLISION:
            reward -= 100

        return reward
    
    
    #####################################################################################
    
    # UNUSED
    
    # def _check_collision(self):

    #     """Check whether the car is colliding with any arena walls.

    #     Returns:
    #         bool: True if a collision is detected.
    #     """
        
    #     return self.arena.check_collision(self.car.body_id)
    
    
    #####################################################################################
    
    def _check_termination(self):

        """Determine whether the episode should terminate.

        Termination occurs if the agent reaches the goal, collides with
        a wall, or exceeds the maximum episode length.

        Returns:
            bool: True if the episode should end.
        """

        if p.getContactPoints(self.car.body_id, self.goal_car.body_id):
            return Termination.GOAL_REACHED

        if self.arena.check_collision(self.car.body_id):
            return Termination.COLLISION

        if self.step_count > self.steps_max:
            return Termination.TIME_LIMIT

        return Termination.NONE
    
    ######################################################################################
    
    def _sample_spawn_pose(self):
        """ search for a valid spawn location and try to spawn something there until no collision """
        half_size = self.arena.world_size / 2
        margin = 0.8
        max_attempts = 200

        for _ in range(max_attempts):

            x = np.random.uniform(-half_size + margin, half_size - margin)
            y = np.random.uniform(-half_size + margin, half_size - margin)

            yaw = np.random.uniform(-np.pi, np.pi)

            pos = [x, y, 0.05]
            orn = p.getQuaternionFromEuler([0, 0, yaw])

            if not self._spawn_collides(pos, orn):
                return pos, orn
        
        raise RuntimeError("Failed to find valid spawn location.")
            
    #######################################################################################
    
    def _spawn_collides(self, pos, orn):
        """ spawn a car and see if it collides with anything """
        temp_car = p.loadURDF(self.car_urdf, pos, orn)

        colliding = False
        for wall_id in self.arena.walls:
            if p.getContactPoints(temp_car, wall_id):
                colliding = True
                break

        p.removeBody(temp_car)

        return colliding