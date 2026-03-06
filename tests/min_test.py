from src.core.bullet_sim import BulletSim
from src.objects.arena import Arena
from src.objects.car import Car
from src.rl.gym_env import CarEnv
from src.config import WORLD_SIZE

env = CarEnv(render=False)
obs, info = env.reset()

obs, info = env.reset()
print("reset ok")

for i in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

print("Manual rollout test passed.")