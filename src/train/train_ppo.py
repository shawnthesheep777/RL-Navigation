import time
import os
import json
from datetime import datetime

import gymnasium as gym
import numpy as np
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

from src.envs.env1 import CarEnv


class ProgressPrintCallback(BaseCallback):
    def __init__(self, total_timesteps, print_freq=10000):
        super().__init__()
        self.total_timesteps = total_timesteps
        self.print_freq = print_freq
        self.start_time = None
        self.next_print = print_freq

    def _on_training_start(self):
        self.start_time = time.time()

    def _on_step(self):
        if self.num_timesteps >= self.next_print:
            elapsed = time.time() - self.start_time
            progress = self.num_timesteps / self.total_timesteps
            eta = elapsed / progress - elapsed if progress > 0 else 0

            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"timesteps={self.num_timesteps}/{self.total_timesteps} "
                f"({progress*100:.1f}%) | "
                f"elapsed={elapsed/60:.1f} min | "
                f"eta={eta/60:.1f} min",
                flush=True
            )

            self.next_print += self.print_freq
        return True



# Callback to save VecNormalize stats during training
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


def make_env(rank, log_dir, env_params, seed=0):
    def _init():
        env = CarEnv(**env_params)

        env = Monitor(
            env,
            f"{log_dir}/monitor_{rank}.csv",
            info_keywords=("termination_reason",)
        )

        env.reset(seed=seed + rank)
        return env

    return _init


def main():
    args = parse_args()

    if (args.resume_model is None) != (args.resume_vecnorm is None):
        raise ValueError("Please provide both --resume_model and --resume_vecnorm, or neither.")

    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_name = (
        f"walls{args.num_random_walls}_"
        f"lidar{int(args.use_lidar)}_"
        f"lr{args.learning_rate}_"
        f"ent{args.ent_coef}_"
        f"ns{args.n_steps}_"
        f"{timestamp}"
    )
    log_dir = f"./logs/{run_name}"
    os.makedirs(log_dir, exist_ok=True)

    # NEW: directory for intermediate checkpoints
    checkpoint_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)


    env_params = {
        "num_random_walls": args.num_random_walls,
        "steps_max": args.steps_max,
        "step_penalty": args.step_penalty,
        "progress_weight": args.progress_weight,
        "collision_weight": args.collision_weight,
        "goal_reached_weight": args.goal_reached_weight,
        "use_lidar": args.use_lidar
    }

    ppo_params = {
        "learning_rate": args.learning_rate,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip_range": args.clip_range,
        "ent_coef": args.ent_coef
    }

    NUM_ENVS = args.num_envs
    total_timesteps = args.total_timesteps

    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(
            {
                "env_params": env_params,
                "ppo_params": ppo_params,
                "num_envs": NUM_ENVS,
                "total_timesteps": total_timesteps,
                "training_time_sec": 0
            },
            f,
            indent=4
        )


    env = SubprocVecEnv(
        [make_env(i, log_dir, env_params, seed=args.seed) for i in range(NUM_ENVS)]
    )

    if args.resume_vecnorm is not None:
        env = VecNormalize.load(args.resume_vecnorm, env)
        print(f"Loaded VecNormalize stats from {args.resume_vecnorm}")
    else:
        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0
        )
        print("Created new VecNormalize wrapper")

    env.training = True
    env.norm_reward = True

    # Resume training from checkpoint
    if args.resume_model is not None:
        model = PPO.load(
            args.resume_model,
            env=env,
            device=args.device
        )
        print(f"Resumed model from {args.resume_model}")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            device=args.device,
            tensorboard_log=log_dir,
            **ppo_params
        )
        print("Created new PPO model")


    # Original training call (for fresh runs)
    # model = PPO(
    #     "MlpPolicy",
    #     env,
    #     verbose=1,
    #     device="cpu",
    #     tensorboard_log=log_dir,
    #     **ppo_params
    # )


    # Save intermediate models inside run directory
    checkpoint_callback = CheckpointCallback(
        save_freq=200_000,
        save_path=checkpoint_dir,
        name_prefix="ppo_car"
    )


    vecnorm_callback = SaveVecNormalizeCallback(
        save_path=checkpoint_dir,
        save_freq=200_000
    )


    start_time = time.time()

    progress_callback = ProgressPrintCallback(
    total_timesteps=total_timesteps,
    print_freq=10000
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, vecnorm_callback, progress_callback],
        progress_bar=True
    )

    elapsed_time = time.time() - start_time

    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(
            {
                "env_params": env_params,
                "ppo_params": ppo_params,
                "num_envs": NUM_ENVS,
                "total_timesteps": total_timesteps,
                "training_time_sec": elapsed_time,
                "seed": args.seed,
                "device": args.device,
                "resume_model": args.resume_model,
                "resume_vecnorm": args.resume_vecnorm
            },
            f,
            indent=4
        )


    # Save final model + normalization
    model.save(f"{log_dir}/ppo_car_final")
    env.save(f"{log_dir}/vecnormalize.pkl")

    env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO for car navigation")

    # environment params
    parser.add_argument("--num_random_walls", type=int, default=3)
    parser.add_argument("--steps_max", type=int, default=1000)
    parser.add_argument("--step_penalty", type=float, default=0.01)
    parser.add_argument("--progress_weight", type=float, default=5.0)
    parser.add_argument("--collision_weight", type=float, default=100.0)
    parser.add_argument("--goal_reached_weight", type=float, default=100.0)
    parser.add_argument("--use_lidar", action="store_true")  

    # PPO params
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--n_steps", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)

    # training params
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--total_timesteps", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume_model", type=str, default=None)
    parser.add_argument("--resume_vecnorm", type=str, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    main()