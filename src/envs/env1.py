import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.core.bullet_sim import BulletSim
from src.control.rrt import RRTEvasionController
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
        lidar_beams = 36,
        heading_weight=0,
        action_repeat = 12,
        min_lidar_weight = 0,
        moving_target=True,
        target_replan_interval=20,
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
        self.lidar_beams = lidar_beams                          # number of lidar beams to generate
        self.lidar_dist = 25                                    # distance each lidar beam shoots out
        self.obs_dim = self.lidar_beams + 8                     # +7 is the car state stuff, goal position, min_lidar
        self.gui = gui                                          # gui = True means visualize the sim
        self.action_repeat = action_repeat                      # number of times to step the simulation before updating the policy -- supposed to train faster...
        self.moving_target = moving_target
        self.target_replan_interval = target_replan_interval

        
        self.step_penalty = step_penalty                        # weight to penalize each step taken
        self.progress_weight = progress_weight                  # weight to reward getting closer to the goal
        self.collision_weight = collision_weight
        self.goal_reached_weight = goal_reached_weight
        self.heading_weight = heading_weight
        self.min_lidar_weight = min_lidar_weight
        
        self.prev_goal_dist = None                              # last step's distance to the goal (from the car)
        self.goal_xy = None
        self.car_pos = None
        self.car_xy = None
        self.car_yaw = None
        self.goal_dist_raw = None
        self.goal_angle = None
        self.min_lidar = .01
        
        # simulation objects
        self.sim = BulletSim(gui=self.gui)
        self.arena = None
        self.car = None
        self.goal_car = None
        self.target_controller = None
        self.current_target_steer = 0.0
        self.current_target_throttle = 0.0
        self.lidar = None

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
        """Reset the environment at the start of an episode.

        This reloads the simulation, regenerates the arena and goal location,
        and spawns the vehicle at its initial position.

        Returns:
            tuple:
                observation (np.ndarray): Initial observation vector.
                info (dict): Additional environment metadata.
        """
        super().reset(seed=seed)

        self.sim.reset()                    # reset sim and relavant parameters
        self.current_steer = 0.0
        self.current_throttle = 0.0
        self.current_target_steer = 0.0
        self.current_target_throttle = 0.0

        #create arena and spawn cars
        #   essentially what this while loop does is attempt to randomly spawn the goal and agent cars. if they spawn inside of something, it tries again. there is a limit to the number of tries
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
        self.car = Car(self.sim, self.car_urdf, pos_agent, orn_agent)           #coords from the while loop are passed into the car constructors
        self.goal_car = Car(self.sim, self.car_urdf, pos_goal, orn_goal)
        self.target_controller = None
        if self.moving_target:
            # The seeker remains policy-controlled. The target gets its own RRT
            # controller so the task becomes chase-evasion instead of navigation
            # to a stationary goal.
            self.target_controller = RRTEvasionController(
                target_car=self.goal_car,
                seeker_car=self.car,
                arena=self.arena,
                steer_max=self.steer_max,
                throttle_max=self.throttle_max,
                rng=self.np_random,
                replan_interval=self.target_replan_interval,
            )
        self.lidar = Lidar(                                                     #init lidar - duh
            self.car.body_id,                                                   #pass in car body id so lidar knows where to attach itself
            goal_id= self.goal_car,
            num_beams=self.lidar_beams, 
            max_distance=self.lidar_dist,
            gui = self.gui
        )

        self.step_count = 0                                                         # reset step count
        
        # calculate intitial distance to goal
        pos, _ = p.getBasePositionAndOrientation(self.car.body_id)                  
        car_xy = np.array(pos[:2])
        goal_pos, _ = p.getBasePositionAndOrientation(self.goal_car.body_id)
        goal_xy = np.array(goal_pos[:2])
        self.prev_goal_dist = np.linalg.norm(car_xy - goal_xy)                      # set the initial distance to the goal (for reward calcs)
        self.goal_xy = np.array(goal_pos[:2])
        
        obs = self._get_obs()                                                       # get the initial observation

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
            # Move the target during each physics substep so both cars evolve on
            # the same simulation clock.
            self._control_target_car()
            self.sim.step()
        
        obs = self._get_obs()                                   # duh
        termination = self._check_termination()
        
        terminated = termination in (                           # if car has reached goal or collided with a wall, simulation ends
            Termination.GOAL_REACHED,
            Termination.COLLISION
        )
        
        truncated = (termination == Termination.TIME_LIMIT)     # has time limit of sim been reached?
        
        reward = self._compute_reward(termination)              # compute reward for this time step

        info = {                                                # debug stuff
            "termination_reason": termination.name,
            "moving_target": self.moving_target,
            "target_steer": self.current_target_steer,
            "target_throttle": self.current_target_throttle,
        }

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

    def _control_target_car(self):
        """Move the target car with RRT when chase-evasion mode is enabled."""
        if self.target_controller is None:
            return

        steer, throttle = self.target_controller.control()
        self.current_target_steer = steer
        self.current_target_throttle = throttle

        # If physics still produces a wall contact, discard the stale path. The
        # next call replans from the corrected current pose.
        if self.arena.check_collision(self.goal_car.body_id):
            self.target_controller.reset()
    
    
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
        self.car_pos = pos
        self.car_xy = np.array(pos[:2])

        yaw = p.getEulerFromQuaternion(orn)[2]
        self.car_yaw = yaw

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
        self.goal_dist_raw = goal_dist
        
        goal_angle = np.arctan2(dy, dx) - yaw
        goal_angle = np.arctan2(np.sin(goal_angle), np.cos(goal_angle))
        goal_dist = np.clip(goal_dist / MAX_DISTANCE, 0, 1)
        goal_angle = goal_angle / np.pi
        self.goal_angle = goal_angle
        
        # lidar state
        lidar = self.lidar.scan()           # generate an array of returned lidar distances
        min_lidar = np.min(lidar)           # this is the min returned lidar distance -- helps with training
        self.min_lidar = min_lidar
        
        # final observation vector
        obs = np.concatenate([
            lidar,
            [min_lidar],
            [goal_dist],
            [np.cos(goal_angle)],
            [np.sin(goal_angle)],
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

        # progress reward
        dist = self.goal_dist_raw                           # distance between goal car and seeker car
        progress =  self.prev_goal_dist - dist              # how much progress toward goal was made this time step?
        progress = np.clip(progress, -1, 1)                 # prevents explosions if the car teleports
        reward = progress * self.progress_weight
        self.prev_goal_dist = dist    
        
        # heading reward
        heading_scale = self.min_lidar
        reward += self.heading_weight * heading_scale * np.cos(self.goal_angle)
        
        #step penalty
        reward -= self.step_penalty                         # penalize every step taken to incentivize faster training
        
        #near wall penalty
        reward -=self.min_lidar_weight * max(0, 1 - self.min_lidar)

        # final rewards given on termination
        if termination == Termination.GOAL_REACHED:
            reward += self.goal_reached_weight

        if termination == Termination.COLLISION:
            reward -= self.collision_weight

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

        if p.getContactPoints(self.car.body_id, self.goal_car.body_id):         # has the seeker reached the goal?
            return Termination.GOAL_REACHED

        if self.arena.check_collision(self.car.body_id):                        # has the seeker collided with a wall?
            return Termination.COLLISION

        if self.step_count > self.steps_max:                                    # has the time limit been reached?
            return Termination.TIME_LIMIT

        return Termination.NONE
    
    ######################################################################################
    
    def _sample_spawn_pose(self):
        """ search for a valid spawn location and try to spawn a car there until no collision """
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
                return pos, orn                                         # returns position of successful spawn location to be used for spawning the actual car
        
        raise RuntimeError("Failed to find valid spawn location.")
            
    #######################################################################################
    
    def _spawn_collides(self, pos, orn):                                # helper method for _sample_spawn_pose()
        """ spawn a car and see if it collides with anything """
        temp_car = p.loadURDF(self.car_urdf, pos, orn)

        colliding = False
        for wall_id in self.arena.walls:
            if p.getContactPoints(temp_car, wall_id):
                colliding = True
                break

        p.removeBody(temp_car)

        return colliding
