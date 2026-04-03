import time
import os
import json
from collections import deque
from datetime import datetime

import gymnasium as gym
import numpy as np

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

from src.envs.env1 import CarEnv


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


def make_env(rank, log_dir, env_params, seed=0):
    def _init():
        env = CarEnv(**env_params)

        env = Monitor(
            env, f"{log_dir}/monitor_{rank}.csv", info_keywords=("termination_reason",)
        )

        env.reset(seed=seed + rank)
        return env

    return _init


def main():
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    log_dir = f"./logs/run_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)

    checkpoint_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    env_params = {
        "num_random_walls": 15,
        "steps_max": 1000,
        "step_penalty": 0.05,
        "progress_weight": 50,
        "collision_weight": 200,
        "goal_reached_weight": 100,
        "lidar_beams": 24,
        "heading_weight": 2,
        "action_repeat": 4,
        "min_lidar_weight": 0.1,
    }

    sac_params = {
        "learning_rate": 3e-4,
        "buffer_size": 1_000_000,
        "batch_size": 256,
        "gamma": 0.99,
        "tau": 0.005,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
    }

    NUM_ENVS = 1
    total_timesteps = 2_000_000

    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(
            {
                "env_params": env_params,
                "sac_params": sac_params,
                "num_envs": NUM_ENVS,
                "total_timesteps": total_timesteps,
                "training_time_sec": 0,
            },
            f,
            indent=4,
        )

    env = SubprocVecEnv([make_env(i, log_dir, env_params) for i in range(NUM_ENVS)])

    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    model = SAC(
        "MlpPolicy", env, verbose=1, device="cuda", tensorboard_log=log_dir, **sac_params
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=200_000, save_path=checkpoint_dir, name_prefix="sac_car"
    )

    vecnorm_callback = SaveVecNormalizeCallback(
        save_path=checkpoint_dir, save_freq=200_000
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
                "sac_params": sac_params,
                "num_envs": NUM_ENVS,
                "total_timesteps": total_timesteps,
                "training_time_sec": elapsed_time,
            },
            f,
            indent=4,
        )

    model.save(f"{log_dir}/sac_car_final")
    env.save(f"{log_dir}/vecnormalize.pkl")

    env.close()


if __name__ == "__main__":
    main()
