## FOLLOWING TRAINING, THIS SCRIPT CAN BE USED TO LOAD AN ENVIRONMENT AND WATCH AS THE CAR ATTEMPTS TO REACH THE GOAL


from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.env1 import CarEnv

def make_env():
    return CarEnv(num_random_walls=15, gui=True)

env = DummyVecEnv([make_env])

env = VecNormalize.load("vecnormalize.pkl", env)
env.training = False
env.norm_reward = False

model = PPO.load("ppo_car_final", env=env)

obs = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)

    if done:
        obs = env.reset()