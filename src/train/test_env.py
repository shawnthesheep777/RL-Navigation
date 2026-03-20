## A DEBUGGING SCRIPT THAT TESTS THE ENVIRONMENT BY RUNNING RANDOM ACTIONS, RENDERS GUI, AND PRINTS OBS/REWARDS
## BEFORE WASTING HOURS TRAINING
## USE BEFORE TRAINING


import numpy as np
from src.envs.env1 import CarEnv
from src.control.control import Controller
import time

# run environment with GUI so you can visually inspect behavior
env = CarEnv(num_random_walls=5, gui=True)

obs, info = env.reset()

print("Observation shape:", obs.shape)

steer_max = env.steer_max
throttle_max = env.throttle_max
controller = Controller(env.car,steer_max,throttle_max)
action = [0,0]
step = 0


#for step in range(5000):
while True:
    # sample random action
    #action = env.action_space.sample()

    controller.control_keyboard()
    action[1] = controller.init_throttle /controller.throttle_max
    action[0] = controller.init_steer /controller.steer_max

    obs, reward, terminated, truncated, info = env.step(action)
    time.sleep(0.05)  
    # check observation validity
    if np.isnan(obs).any():
        print("NaN detected in observation!")
        break

    if np.isinf(obs).any():
        print("Inf detected in observation!")
        break

    # print occasional debug info
    if step % 40 == 0:
    #     print(f"step={step}")
    #     print("reward:", reward)
    #     print("termination:", info.get("termination_reason"))
        #Debugging Reward Status
        print("=" * 80)
        #print("self obstacle: ",env.obstacle)
        print(f"self.guassian_reward : {env.guassian_reward  :7.7f}")
        #print(f"Distance_Reward:       {env.Distance_Reward:7.7f}")
        print(f"step_penalty:          {-env.step_penalty:7.7f}")
        print(f"stagnation_reward:     {env.stagnation_reward:7.7f}")
        print(f"Obstacle_Reward:       {env.Obstacle_Reward:7.7f}")
        print(f"Total_Reward:          {env.T_reward :7.7f}")

    step+=1 
        
        

    if terminated or truncated:
        print("Episode ended:", info)
        obs, info = env.reset()

env.close()