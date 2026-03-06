from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from src.rl.gym_env import CarEnv


def main():
    env = CarEnv(render=False)

    print("Checking env...")
    check_env(env, warn=True)
    print("Env check passed.")

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        n_steps=256,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
    )

    print("Starting PPO smoke test...")
    model.learn(total_timesteps=2000)
    print("PPO smoke test finished.")


if __name__ == "__main__":
    main()