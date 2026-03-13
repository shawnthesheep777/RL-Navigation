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
    def __init__(
        self, 
        num_random_walls=15, 
        steps_max = 1000, 
        gui=False,
        step_penalty=0.01,
        progress_weight = 5,
        collision_weight = 100,
        goal_reached_weight = 100,
        use_lidar=False
    ):
        """Initialize the simulation environment.

        Args:
            num_random_walls (int): Number of randomly generated walls
                added to the arena in addition to the boundary walls.
        """
        super().__init__()
        
        # general parameters
        self.steer_max = .6                                     # in rad, from urdf
        self.throttle_max = 50                                  # arbitrary -- change later?
        self.current_steer = 0.0                                # keep track of current input steering value
        self.current_throttle = 0.0                             # keep track of current input throttle value
        self.num_random_walls = num_random_walls                # number of random walls to generate in the arena
        self.num_walls = 4 + self.num_random_walls              # the 4 comes from the boundary walls
        self.steps_max = steps_max                              # simulation step limit
        self.car_urdf = "src/urdf/realistic_car.urdf"           # path to car urdf file
        self.lidar_beams = 36                                   # number of lidar beams to generate
        self.lidar_dist = 25                                    # distance each lidar beam shoots out
        self.use_lidar = use_lidar
        if self.use_lidar:
            self.obs_dim = self.lidar_beams + 7                     # +7 is the car state stuff, goal position, min_lidar
        else:
            self.obs_dim = 6
        self.gui = gui                                          # gui = True means visualize the sim
        self.step_penalty = step_penalty                        # weight to penalize each step taken
        self.progress_weight = progress_weight                  # weight to reward getting closer to the goal
        self.collision_weight = collision_weight
        self.goal_reached_weight = goal_reached_weight
        self.action_repeat = 12                                 # number of times to step the simulation before updating the policy -- supposed to train faster...
        self.prev_goal_dist = None                              # last step's distance to the goal (from the car)
        
        # simulation objects
        self.sim = BulletSim(gui=self.gui)
        self.arena = None
        self.car = None
        self.goal_car = None
        self.lidar = None
        self.use_lidar = use_lidar

        # ACTION SPACE
        # steer, throttle                                       # defines an "action space" that conforms to the desired gymnasium layout
        self.action_space = spaces.Box(                         # these values are normalized (max throttle = 1, min throttle = -1). scaled later in the step function
            low=np.array([-1, -1]),
            high=np.array([1, 1]),
            dtype=np.float32
        )

        # OBSERVATION SPACE                                     # defines an "action space" that conforms to the desired gymnasium layout
        self.observation_space = spaces.Box(                    # contains lidar beam distances (self.lidar_beams of them), distance to goal, heading angle difference to goal, forward velocity of car in its frame, yaw rate of car, steering angle, throttle value, and min lidar distance 
            low=-1,
            high=1,
            shape=(self.obs_dim,),
            dtype=np.float32
        )
        
        
        
    ##################################################################################
        
    def reset(self, seed=None, options=None):
        """
        Reset the environment to start a new episode.

        This method performs a full environment reset by:
            1. Resetting the PyBullet simulation.
            2. Rebuilding the arena with randomly generated walls.
            3. Sampling valid spawn poses for the agent car and the goal car.
            4. Ensuring both cars spawn without collisions and are sufficiently
            far apart from each other.
            5. Initializing sensors (LiDAR) and environment state variables.

        Spawn logic:
            The environment attempts up to 20 times to generate a valid arena
            and spawn configuration. Each attempt:
                - Samples a collision-free pose for the agent.
                - Samples a collision-free pose for the goal car.
                - Ensures the goal is at least 3 meters away from the agent.
                - Spawns both cars and verifies no collisions with walls
                or each other.

            If a valid configuration cannot be found after 20 attempts,
            the reset fails and raises a RuntimeError.

        Args:
            seed (int, optional):
                Random seed used by Gymnasium to initialize the environment's
                RNG (`self.np_random`) for reproducible resets.

            options (dict, optional):
                Additional environment-specific reset options (unused here but
                included for Gymnasium API compatibility).

        Returns:
            tuple:
                observation (np.ndarray):
                    Initial observation vector for the agent.

                info (dict):
                    Additional diagnostic information (empty here).
        """
        super().reset(seed=seed)

        self.sim.reset()
        self.current_steer = 0.0
        self.current_throttle = 0.0
        self.car = None
        self.goal_car = None
        self.lidar = None

        tries = 0
        while tries < 20:
            tries += 1

            # build a fresh arena
            self.arena = Arena(self.sim, num_random_walls=self.num_random_walls)

            try:
                # sample agent pose
                pos_agent, orn_agent = self._sample_spawn_pose()

                # sample goal pose with retry cap
                goal_tries = 0
                while goal_tries < 20:
                    goal_tries += 1
                    pos_goal, orn_goal = self._sample_spawn_pose()

                    agent_xy = np.array(pos_agent[:2])
                    goal_xy = np.array(pos_goal[:2])

                    if np.linalg.norm(agent_xy - goal_xy) > 3.0:
                        break
                else:
                    raise RuntimeError("Could not place goal far enough from agent.")

                # actually spawn both cars
                self.car = Car(self.sim, self.car_urdf, pos_agent, orn_agent)
                self.goal_car = Car(self.sim, self.car_urdf, pos_goal, orn_goal)

                # force collision detection after loading
                p.performCollisionDetection()

                # reject bad spawn
                if self._spawn_configuration_invalid():
                    self._remove_spawned_bodies()
                    continue

                # success
                break

            except RuntimeError as e:
                print(f"Spawn failed: {e}")
                self._remove_spawned_bodies()

        else:
            raise RuntimeError("Environment reset failed after 20 attempts.")

        if self.use_lidar:
            self.lidar = Lidar(
            self.car.body_id,
            num_beams=self.lidar_beams,
            max_distance=self.lidar_dist,
            gui=self.gui
        )
        else:
            self.lidar = None

        self.step_count = 0

        # calculate initial distance to goal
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
        
        steer = action[0] * self.steer_max                      # convert normalized action commands into actual values
        throttle = action[1] * self.throttle_max
        self.current_steer = steer                              # record current action commands
        self.current_throttle = throttle

        for _ in range(self.action_repeat):                     # run multiple physics steps per policy execution -- time saver 
            self.car.set_steering(steer)
            self.car.set_throttle(throttle, steer)
            self.sim.step()
        
        obs = self._get_obs()                                   # duh
        termination = self._check_termination()
        
        terminated = termination in (                           # if car has reached goal or collided with a wall, simulation ends
            Termination.GOAL_REACHED,
            Termination.COLLISION
        )
        
        truncated = (termination == Termination.TIME_LIMIT)     # has time limit of sim been reached?
        
        reward = self._compute_reward(termination)              # compute reward for this time step

        info = {"termination_reason": termination.name}         # debug stuff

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
        - minimum returned lidar distance (helps with collision avoidance)

        Returns:
            np.ndarray: Flattened observation vector of size `obs_dim`.
        """
       
        MAX_DISTANCE = np.sqrt(2) * self.arena.world_size   # corner to corner dist of arena -- for normalizing positions
        MAX_SPEED = 10.0                                    # technically not true, but close enough
        MAX_YAW_RATE = 5.0                                  # technically not true, but close enough
        
        # Seeker CAR STATE
        pos, orn = p.getBasePositionAndOrientation(self.car.body_id)        # get car position and velocity (linear and angular)
        vel, ang_vel = p.getBaseVelocity(self.car.body_id)

        yaw = p.getEulerFromQuaternion(orn)[2]

        vx, vy, _ = vel
        yaw_rate = ang_vel[2]
        forward_vel = np.cos(yaw) * vx + np.sin(yaw) * vy                   # compute forward velocity in car frame

        forward_vel = np.clip(forward_vel / MAX_SPEED, -1, 1)               # clip state values - helps with training
        yaw_rate = np.clip(yaw_rate / MAX_YAW_RATE, -1, 1)
        steering = self.current_steer / self.steer_max                      # normalize current action/control values
        throttle = self.current_throttle / self.throttle_max

        # GOAL CAR state
        goal_pos, _ = p.getBasePositionAndOrientation(self.goal_car.body_id)        # find distance between goal car and seeker car
        dx = goal_pos[0] - pos[0]
        dy = goal_pos[1] - pos[1]
        goal_dist = np.sqrt(dx**2 + dy**2)
        goal_angle = np.arctan2(dy, dx) - yaw
        goal_angle = np.arctan2(np.sin(goal_angle), np.cos(goal_angle))
        
        goal_dist = np.clip(goal_dist / MAX_DISTANCE, 0, 1)
        goal_angle = goal_angle / np.pi
        
        if self.use_lidar:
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
        else:
            obs = np.array([
                goal_dist,
                goal_angle,
                forward_vel,
                yaw_rate,
                steering,
                throttle
            ], dtype=np.float32)

        return obs.astype(np.float32)
    
    
    #####################################################################################
    
    def _compute_reward(self, termination):
        
        """Compute the reward based on distance to the goal and collisions.

        Returns:
            float: Reward for the current timestep.
        """
        
        pos, _ = p.getBasePositionAndOrientation(self.car.body_id)                  # get seeker car position
        car_xy = np.array(pos[:2])
        
        goal_pos, _ = p.getBasePositionAndOrientation(self.goal_car.body_id)        # get goal car position
        goal_xy = np.array(goal_pos[:2])

        dist = np.linalg.norm(car_xy - goal_xy)             # distance between goal car and seeker car
        progress =  self.prev_goal_dist - dist              # how much progress toward goal was made this time step?
        progress = np.clip(progress, -1, 1)                 # prevents explosions if the car teleports
        reward = progress * self.progress_weight
        self.prev_goal_dist = dist    
        
        reward -= self.step_penalty                         # penalize every step taken to incentivize faster training

        # final rewards given on termination
        if termination == Termination.GOAL_REACHED:
            reward += self.goal_reached_weight

        if termination == Termination.COLLISION:
            reward -= self.collision_weight

        return reward
    
    
    #####################################################################################
        
    def _check_collision(self):

        """Check whether the car is colliding with any arena walls.

        Returns:
            bool: True if a collision is detected.
        """
        
        return self.arena.check_collision(self.car.body_id)
        
    def _check_termination(self):

        """Determine whether the episode should terminate.

        Termination occurs if the agent reaches the goal, collides with
        a wall, or exceeds the maximum episode length.

        Returns:
            bool: True if the episode should end.
        """

        if p.getContactPoints(self.car.body_id, self.goal_car.body_id):         # has the seeker reached the goal?
            return Termination.GOAL_REACHED

        if self.arena.check_collision(self.car.body_id):                        # has the seeker collided with a wall?
            return Termination.COLLISION

        if self.step_count >= self.steps_max:                                    # has the time limit been reached?
            return Termination.TIME_LIMIT

        return Termination.NONE
    
    ######################################################################################
    
    def _sample_spawn_pose(self):
        """ search for a valid spawn location and try to spawn a car there until no collision """
        half_size = self.arena.world_size / 2
        margin = 0.8
        max_attempts = 200

        for _ in range(max_attempts):

            x = self.np_random.uniform(-half_size + margin, half_size - margin)
            y = self.np_random.uniform(-half_size + margin, half_size - margin)

            yaw = self.np_random.uniform(-np.pi, np.pi)

            pos = [x, y, 0.05]
            orn = p.getQuaternionFromEuler([0, 0, yaw])

            if not self._spawn_collides(pos, orn):
                return pos, orn                                         # returns position of successful spawn location to be used for spawning the actual car
        
        raise RuntimeError("Failed to find valid spawn location.")
            
    #######################################################################################
    
    def _spawn_collides(self, pos, orn):                                # helper method for _sample_spawn_pose()
        """ spawn a car and see if it collides with anything """
        temp_car = p.loadURDF(self.car_urdf, pos, orn)
        p.performCollisionDetection()
        colliding = False
        for wall_id in self.arena.walls:
            if p.getContactPoints(temp_car, wall_id):
                colliding = True
                break

        p.removeBody(temp_car)

        return colliding
    

    def _remove_spawned_bodies(self):
        """Remove spawned cars if they exist."""
        if self.car is not None:
            try:
                p.removeBody(self.car.body_id)
            except Exception:
                pass
            self.car = None

        if self.goal_car is not None:
            try:
                p.removeBody(self.goal_car.body_id)
            except Exception:
                pass
            self.goal_car = None


    def _spawn_configuration_invalid(self):
        """Check whether the spawned agent/goal configuration is invalid."""
        if self.car is None or self.goal_car is None:
            return True

        # car-car overlap
        if p.getContactPoints(self.car.body_id, self.goal_car.body_id):
            return True

        # agent-wall overlap
        if self.arena.check_collision(self.car.body_id):
            return True

        # goal-wall overlap
        if self.arena.check_collision(self.goal_car.body_id):
            return True

        return False