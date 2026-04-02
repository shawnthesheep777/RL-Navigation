import time
import os
import json
from collections import deque
from datetime import datetime
import argparse

import gymnasium as gym
import numpy as np

from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

from src.envs.env1 import CarEnv


# Callbacks (unchanged)

class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, save_path, save_freq):
        super().__init__()
        self.save_path = save_path
        self.save_freq = save_freq

    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            self.training_env.save(
                os.path.join(self.save_path, f"vecnormalize_{self.num_timesteps}.pkl")
            )
        return True


class SuccessRateCallback(BaseCallback):
    def __init__(self, window_size=50):
        super().__init__()
        self.window_size = window_size
        self.recent_successes = deque(maxlen=window_size)

    def _on_step(self):
        infos = self.locals.get("infos", [])

        for info in infos:
            if "episode" not in info:
                continue

            termination_reason = info.get("termination_reason")
            if termination_reason is None:
                termination_reason = info["episode"].get("termination_reason")

            success = int(termination_reason == "GOAL_REACHED")
            self.recent_successes.append(success)

            success_rate = float(np.mean(self.recent_successes))
            self.logger.record("rollout/success_rate", success_rate)

        return True


# Env factory (single env -- recc by chat)

def make_env(log_dir, env_params, seed=0):
    def _init():
        env = CarEnv(**env_params)
        env = Monitor(
            env,
            f"{log_dir}/monitor.csv",
            info_keywords=("termination_reason",),
        )
        env.reset(seed=seed)
        return env

    return _init



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str, required=True)
    args = parser.parse_args()

    log_dir = args.log_dir
    os.makedirs(log_dir, exist_ok=True)
    
    checkpoint_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Agent spins in place, ↑ progress_weight
    # Agent freezes, ↓ collision_weight
    # Agent crashes constantly, ↑ min_lidar_weight
    # Learning unstable, ↓ ALL weights (scale down)
    env_params = {
        "num_random_walls": 15,                                 
        "steps_max": 1000,                                      
        "step_penalty": 0.02,                   # Encourages efficiency, Too high → agent rushes and crashes     
        "progress_weight": 15,                  # Too high → Q-values explode, Too low → agent doesn’t move
        "collision_weight": 75,                 # If too large → agent learns to freeze
        "goal_reached_weight": 100,             # Keep this relatively high
        "lidar_beams": 24,
        "heading_weight": 1.0,                  # Helps early training
        "action_repeat": 4,
        "min_lidar_weight": 0.05,               # Prevents wall hugging, Keep small to avoid dominating behavior
    }

    td3_params = {
        "learning_rate": 3e-4,
        "buffer_size": 1_000_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.995,
        "train_freq": (1, "step"),
        "gradient_steps": 1,
        "policy_delay": 2,
    }

    total_timesteps = 100_000

    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(
            {
                "env_params": env_params,
                "td3_params": td3_params,
                "total_timesteps": total_timesteps,
                "training_time_sec": 0,
            },
            f,
            indent=4,
        )

    # TD3 → use single env
    env = DummyVecEnv([make_env(log_dir, env_params)])

    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    # Action noise (VERY important for TD3)
    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions)
    )

    model = TD3(
        "MlpPolicy",
        env,
        action_noise=action_noise,
        verbose=1,
        device="auto",
        tensorboard_log=os.path.join(log_dir, "tb"),
        **td3_params,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=500_000,
        save_path=checkpoint_dir,
        name_prefix="td3_car",
    )

    vecnorm_callback = SaveVecNormalizeCallback(
        save_path=checkpoint_dir,
        save_freq=200_000,
    )

    success_rate_callback = SuccessRateCallback(window_size=50)

    start_time = time.time()

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, vecnorm_callback, success_rate_callback],
        progress_bar=True,
    )

    elapsed_time = time.time() - start_time

    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(
            {
                "env_params": env_params,
                "td3_params": td3_params,
                "total_timesteps": total_timesteps,
                "training_time_sec": elapsed_time,
            },
            f,
            indent=4,
        )

    model.save(f"{log_dir}/td3_car_final")
    env.save(f"{log_dir}/vecnormalize.pkl")

    env.close()


if __name__ == "__main__":
    main()