import time
import os
import json
import argparse
from collections import deque
from datetime import datetime

import gymnasium as gym
import numpy as np

from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

from src.envs.env1 import CarEnv


DEFAULT_ENV_PARAMS = {
    "num_random_walls": 15,
    "steps_max": 1000,
    "step_penalty": 0.02,
    "progress_weight": 15,
    "collision_weight": 75,
    "goal_reached_weight": 100,
    "lidar_beams": 24,
    "heading_weight": 1.0,
    "action_repeat": 4,
    "min_lidar_weight": 0.05,
}

DEFAULT_TD3_PARAMS = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "learning_starts": 10_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.995,
    "train_freq": 1,
    "gradient_steps": 1,
    "policy_delay": 2,
    "action_noise_sigma": 0.1,
}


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train TD3 for the car environment with configurable hyperparameters."
    )

    parser.add_argument("--run-name", type=str, default=None, help="Human-readable run label.")
    parser.add_argument("--output-root", type=str, default="./logs_td3", help="Directory for run outputs.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device, for example cpu or cuda.")
    parser.add_argument("--total-timesteps", type=int, default=100_000, help="Total TD3 timesteps.")
    parser.add_argument("--checkpoint-freq", type=int, default=200_000, help="Checkpoint save frequency.")

    parser.add_argument("--num-random-walls", type=int, default=DEFAULT_ENV_PARAMS["num_random_walls"])
    parser.add_argument("--steps-max", type=int, default=DEFAULT_ENV_PARAMS["steps_max"])
    parser.add_argument("--step-penalty", type=float, default=DEFAULT_ENV_PARAMS["step_penalty"])
    parser.add_argument("--progress-weight", type=float, default=DEFAULT_ENV_PARAMS["progress_weight"])
    parser.add_argument("--collision-weight", type=float, default=DEFAULT_ENV_PARAMS["collision_weight"])
    parser.add_argument(
        "--goal-reached-weight",
        type=float,
        default=DEFAULT_ENV_PARAMS["goal_reached_weight"],
    )
    parser.add_argument("--lidar-beams", type=int, default=DEFAULT_ENV_PARAMS["lidar_beams"])
    parser.add_argument("--heading-weight", type=float, default=DEFAULT_ENV_PARAMS["heading_weight"])
    parser.add_argument("--action-repeat", type=int, default=DEFAULT_ENV_PARAMS["action_repeat"])
    parser.add_argument(
        "--min-lidar-weight",
        type=float,
        default=DEFAULT_ENV_PARAMS["min_lidar_weight"],
    )

    parser.add_argument("--learning-rate", type=float, default=DEFAULT_TD3_PARAMS["learning_rate"])
    parser.add_argument("--buffer-size", type=int, default=DEFAULT_TD3_PARAMS["buffer_size"])
    parser.add_argument("--learning-starts", type=int, default=DEFAULT_TD3_PARAMS["learning_starts"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TD3_PARAMS["batch_size"])
    parser.add_argument("--tau", type=float, default=DEFAULT_TD3_PARAMS["tau"])
    parser.add_argument("--gamma", type=float, default=DEFAULT_TD3_PARAMS["gamma"])
    parser.add_argument("--train-freq", type=int, default=DEFAULT_TD3_PARAMS["train_freq"])
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=DEFAULT_TD3_PARAMS["gradient_steps"],
    )
    parser.add_argument("--policy-delay", type=int, default=DEFAULT_TD3_PARAMS["policy_delay"])
    parser.add_argument(
        "--action-noise-sigma",
        type=float,
        default=DEFAULT_TD3_PARAMS["action_noise_sigma"],
        help="Standard deviation multiplier for NormalActionNoise.",
    )

    return parser.parse_args()


def build_run_name(run_name):
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    if not run_name:
        return f"td3_run_{timestamp}"

    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in run_name)
    safe_name = safe_name.strip("_")
    return f"{safe_name}_{timestamp}" if safe_name else f"td3_run_{timestamp}"


def build_config(args):
    env_params = {
        "num_random_walls": args.num_random_walls,
        "steps_max": args.steps_max,
        "step_penalty": args.step_penalty,
        "progress_weight": args.progress_weight,
        "collision_weight": args.collision_weight,
        "goal_reached_weight": args.goal_reached_weight,
        "lidar_beams": args.lidar_beams,
        "heading_weight": args.heading_weight,
        "action_repeat": args.action_repeat,
        "min_lidar_weight": args.min_lidar_weight,
    }

    td3_params = {
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "learning_starts": args.learning_starts,
        "batch_size": args.batch_size,
        "tau": args.tau,
        "gamma": args.gamma,
        "train_freq": (args.train_freq, "step"),
        "gradient_steps": args.gradient_steps,
        "policy_delay": args.policy_delay,
    }

    return env_params, td3_params


def write_config(log_dir, env_params, td3_params, total_timesteps, elapsed_time, args):
    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(
            {
                "run_name": os.path.basename(log_dir),
                "env_params": env_params,
                "td3_params": td3_params,
                "total_timesteps": total_timesteps,
                "training_time_sec": elapsed_time,
                "seed": args.seed,
                "device": args.device,
                "checkpoint_freq": args.checkpoint_freq,
                "action_noise_sigma": args.action_noise_sigma,
            },
            f,
            indent=4,
        )


def main():
    args = parse_args()
    run_name = build_run_name(args.run_name)
    log_dir = os.path.join(args.output_root, run_name)
    os.makedirs(log_dir, exist_ok=True)

    checkpoint_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    env_params, td3_params = build_config(args)
    total_timesteps = args.total_timesteps

    write_config(log_dir, env_params, td3_params, total_timesteps, 0, args)

    env = DummyVecEnv([make_env(log_dir, env_params, seed=args.seed)])
    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=args.action_noise_sigma * np.ones(n_actions),
    )

    model = TD3(
        "MlpPolicy",
        env,
        action_noise=action_noise,
        verbose=1,
        device=args.device,
        tensorboard_log=log_dir,
        seed=args.seed,
        **td3_params,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=checkpoint_dir,
        name_prefix="td3_car",
    )

    vecnorm_callback = SaveVecNormalizeCallback(
        save_path=checkpoint_dir,
        save_freq=args.checkpoint_freq,
    )

    success_rate_callback = SuccessRateCallback(window_size=50)

    start_time = time.time()

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, vecnorm_callback, success_rate_callback],
        progress_bar=True,
    )

    elapsed_time = time.time() - start_time

    write_config(log_dir, env_params, td3_params, total_timesteps, elapsed_time, args)

    model.save(f"{log_dir}/td3_car_final")
    env.save(f"{log_dir}/vecnormalize.pkl")

    env.close()


if __name__ == "__main__":
    main()
