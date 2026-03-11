# vis_trained_policy.py
# Script to visualize a trained CarEnv policy from a specific run

import os
import argparse
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.env1 import CarEnv

def make_env(env_params):
    """Factory to create a single CarEnv instance wrapped in DummyVecEnv."""
    def _init():
        env = CarEnv(gui=True, **env_params)
        return env
    return _init

def main(run_label: str):
    run_path = os.path.join("./logs", run_label)

    if not os.path.exists(run_path):
        raise FileNotFoundError(f"Run folder {run_path} does not exist.")

    # Load environment parameters from config.json
    config_file = os.path.join(run_path, "config.json")
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file {config_file} not found in run folder.")
    
    import json
    with open(config_file, "r") as f:
        config = json.load(f)

    env_params = config["env_params"]

    # Create DummyVecEnv for evaluation
    env = DummyVecEnv([make_env(env_params)])

    # Load normalization statistics
    vecnormalize_file = os.path.join(run_path, "vecnormalize.pkl")
    if not os.path.exists(vecnormalize_file):
        raise FileNotFoundError(f"VecNormalize file {vecnormalize_file} not found.")
    env = VecNormalize.load(vecnormalize_file, env)
    env.training = False
    env.norm_reward = False

    # Load trained model
    model_file = os.path.join(run_path, "ppo_car_final.zip")
    if not os.path.exists(model_file):
        model_file = os.path.join(run_path, "ppo_car_final")  # fallback
    model = PPO.load(model_file, env=env, device="cpu")

    print(f"Loaded model from {model_file}. Running evaluation...")

    obs = env.reset()
    if isinstance(obs, tuple):  # handle Gymnasium style
        obs, _ = obs

    done = False
    step_count = 0

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            step_result = env.step(action)

            # Gymnasium returns obs, reward, terminated, truncated, info
            if len(step_result) == 5:
                obs, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                obs, reward, done, info = step_result

            if done:
                obs = env.reset()
                if isinstance(obs, tuple):
                    obs, _ = obs
                step_count = 0

            step_count += 1

    except KeyboardInterrupt:
        print("Evaluation interrupted by user.")

    finally:
        env.close()
        print("Environment closed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a trained CarEnv policy.")
    parser.add_argument("--run", type=str, required=True, help="Run folder label, e.g., run_2026_03_11_13_31_24")
    args = parser.parse_args()

    main(args.run)