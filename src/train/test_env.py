## A DEBUGGING SCRIPT THAT TESTS THE ENVIRONMENT BY RUNNING RANDOM ACTIONS, RENDERS GUI, AND PRINTS OBS/REWARDS
## BEFORE WASTING HOURS TRAINING
## USE BEFORE TRAINING


import numpy as np
from src.envs.env1 import CarEnv

# run environment with GUI so you can visually inspect behavior
env = CarEnv(num_random_walls=15)
env.gui = True

obs, info = env.reset()

print("Observation shape:", obs.shape)

for step in range(5000):

    # sample random action
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    # check observation validity
    if np.isnan(obs).any():
        print("NaN detected in observation!")
        break

    if np.isinf(obs).any():
        print("Inf detected in observation!")
        break

    # print occasional debug info
    if step % 100 == 0:
        print(f"step={step}")
        print("reward:", reward)
        print("termination:", info.get("termination_reason"))

    if terminated or truncated:
        print("Episode ended:", info)
        obs, info = env.reset()

env.close()