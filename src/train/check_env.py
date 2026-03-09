## USES OFFICIAL SB3 FUNCTION TO CHECK THE VALIDITY OF THE ENVIRONMENT WE CREATED
## THIS SCRIPT RUNS IT MULTIPLE TIMES TO TRY TO CATCH ERRORS
## USE BEFORE TRAINING


from stable_baselines3.common.env_checker import check_env
from src.envs.env1 import CarEnv

env = CarEnv(num_random_walls=15)

check_env(env)

for episode in range(100):

    obs, _ = env.reset()

    done = False

    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

print("100 random episodes completed successfully.")