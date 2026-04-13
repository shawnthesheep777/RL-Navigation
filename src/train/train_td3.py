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
    "moving_target": True,
    "target_replan_interval": 20,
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
    parser.add_argument(
        "--curriculum-stages",
        type=str,
        default=None,
        help=(
            "Optional JSON list of TD3 curriculum stages. Each stage may set "
            "'name', 'total_timesteps', and env overrides either inline or under "
            "'env_params'. Example: "
            "'[{\"name\":\"easy\",\"total_timesteps\":50000,\"num_random_walls\":5},"
            "{\"name\":\"hard\",\"total_timesteps\":100000,\"num_random_walls\":15}]'"
        ),
    )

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
    parser.add_argument(
        "--stationary-target",
        action="store_true",
        help="Disable RRT target motion and use the old stationary target.",
    )
    parser.add_argument(
        "--target-replan-interval",
        type=int,
        default=DEFAULT_ENV_PARAMS["target_replan_interval"],
        help="Environment steps between target RRT replans.",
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
        "moving_target": not args.stationary_target,
        "target_replan_interval": args.target_replan_interval,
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


def parse_curriculum_stages(curriculum_stages_arg, base_env_params, default_total_timesteps):
    if not curriculum_stages_arg:
        return []

    try:
        raw_stages = json.loads(curriculum_stages_arg)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --curriculum-stages JSON: {exc}") from exc

    if not isinstance(raw_stages, list) or not raw_stages:
        raise ValueError("--curriculum-stages must be a non-empty JSON list.")

    stages = []
    valid_env_keys = set(base_env_params.keys())

    for index, raw_stage in enumerate(raw_stages, start=1):
        if not isinstance(raw_stage, dict):
            raise ValueError(f"Curriculum stage {index} must be a JSON object.")

        stage_env_params = dict(base_env_params)
        nested_env_params = raw_stage.get("env_params", {})
        if nested_env_params is None:
            nested_env_params = {}
        if not isinstance(nested_env_params, dict):
            raise ValueError(f"Curriculum stage {index} field 'env_params' must be an object.")

        inline_env_overrides = {
            key: value for key, value in raw_stage.items() if key in valid_env_keys
        }
        unknown_keys = set(raw_stage.keys()) - valid_env_keys - {"name", "total_timesteps", "env_params"}
        if unknown_keys:
            unknown_keys_str = ", ".join(sorted(unknown_keys))
            raise ValueError(f"Curriculum stage {index} has unknown keys: {unknown_keys_str}")

        stage_env_params.update(nested_env_params)
        stage_env_params.update(inline_env_overrides)

        stage_name = raw_stage.get("name") or f"stage_{index}"
        safe_stage_name = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(stage_name)
        ).strip("_")
        if not safe_stage_name:
            safe_stage_name = f"stage_{index}"

        stage_total_timesteps = raw_stage.get("total_timesteps", default_total_timesteps)
        if not isinstance(stage_total_timesteps, int) or stage_total_timesteps <= 0:
            raise ValueError(
                f"Curriculum stage {index} must define a positive integer total_timesteps."
            )

        stages.append(
            {
                "name": safe_stage_name,
                "total_timesteps": stage_total_timesteps,
                "env_params": stage_env_params,
            }
        )

    return stages


def write_config(
    log_dir,
    env_params,
    td3_params,
    total_timesteps,
    elapsed_time,
    args,
    curriculum_stages=None,
):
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
                "curriculum_stages": curriculum_stages or [],
            },
            f,
            indent=4,
        )


def build_env(log_dir, env_params, seed):
    env = DummyVecEnv([make_env(log_dir, env_params, seed=seed)])
    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )
    return env


def train_stage(
    *,
    stage_index,
    stage,
    stage_log_dir,
    checkpoint_freq,
    seed,
    action_noise_sigma,
    device,
    td3_params,
    prior_stage_model_path=None,
    prior_stage_vecnormalize_path=None,
):
    os.makedirs(stage_log_dir, exist_ok=True)

    checkpoint_dir = os.path.join(stage_log_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    env = build_env(stage_log_dir, stage["env_params"], seed=seed)
    if prior_stage_vecnormalize_path:
        env.close()
        env = DummyVecEnv([make_env(stage_log_dir, stage["env_params"], seed=seed)])
        env = VecNormalize.load(prior_stage_vecnormalize_path, env)
        env.training = True
        env.norm_reward = True

    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=action_noise_sigma * np.ones(n_actions),
    )

    if prior_stage_model_path:
        model = TD3.load(
            prior_stage_model_path,
            env=env,
            device=device,
        )
        model.action_noise = action_noise
        model.tensorboard_log = stage_log_dir
    else:
        model = TD3(
            "MlpPolicy",
            env,
            action_noise=action_noise,
            verbose=1,
            device=device,
            tensorboard_log=stage_log_dir,
            seed=seed,
            **td3_params,
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=checkpoint_dir,
        name_prefix="td3_car",
    )

    vecnorm_callback = SaveVecNormalizeCallback(
        save_path=checkpoint_dir,
        save_freq=checkpoint_freq,
    )

    success_rate_callback = SuccessRateCallback(window_size=50)

    start_time = time.time()
    model.learn(
        total_timesteps=stage["total_timesteps"],
        callback=[checkpoint_callback, vecnorm_callback, success_rate_callback],
        progress_bar=True,
        reset_num_timesteps=(stage_index == 0),
    )
    elapsed_time = time.time() - start_time

    stage_model_path = os.path.join(stage_log_dir, "td3_car_final")
    stage_vecnormalize_path = os.path.join(stage_log_dir, "vecnormalize.pkl")
    model.save(stage_model_path)
    env.save(stage_vecnormalize_path)
    env.close()

    return {
        "name": stage["name"],
        "log_dir": stage_log_dir,
        "env_params": stage["env_params"],
        "total_timesteps": stage["total_timesteps"],
        "training_time_sec": elapsed_time,
        "model_path": f"{stage_model_path}.zip",
        "vecnormalize_path": stage_vecnormalize_path,
    }


def main():
    args = parse_args()
    run_name = build_run_name(args.run_name)
    log_dir = os.path.join(args.output_root, run_name)
    os.makedirs(log_dir, exist_ok=True)

    env_params, td3_params = build_config(args)
    curriculum_stages = parse_curriculum_stages(
        args.curriculum_stages,
        env_params,
        args.total_timesteps,
    )
    use_curriculum = bool(curriculum_stages)
    if not curriculum_stages:
        curriculum_stages = [
            {
                "name": "stage_1",
                "total_timesteps": args.total_timesteps,
                "env_params": env_params,
            }
        ]

    total_timesteps = sum(stage["total_timesteps"] for stage in curriculum_stages)

    write_config(
        log_dir,
        curriculum_stages[-1]["env_params"],
        td3_params,
        total_timesteps,
        0,
        args,
        curriculum_stages=curriculum_stages,
    )

    all_start_time = time.time()
    prior_stage_model_path = None
    prior_stage_vecnormalize_path = None
    stage_summaries = []

    for stage_index, stage in enumerate(curriculum_stages):
        stage_log_dir = (
            os.path.join(log_dir, stage["name"])
            if use_curriculum
            else log_dir
        )
        stage_summary = train_stage(
            stage_index=stage_index,
            stage=stage,
            stage_log_dir=stage_log_dir,
            checkpoint_freq=args.checkpoint_freq,
            seed=args.seed,
            action_noise_sigma=args.action_noise_sigma,
            device=args.device,
            td3_params=td3_params,
            prior_stage_model_path=prior_stage_model_path,
            prior_stage_vecnormalize_path=prior_stage_vecnormalize_path,
        )
        stage_summaries.append(stage_summary)
        prior_stage_model_path = stage_summary["model_path"]
        prior_stage_vecnormalize_path = stage_summary["vecnormalize_path"]

    elapsed_time = time.time() - all_start_time

    final_stage = stage_summaries[-1]
    final_model = TD3.load(final_stage["model_path"], device=args.device)
    final_model.save(f"{log_dir}/td3_car_final")

    if os.path.exists(final_stage["vecnormalize_path"]):
        with open(final_stage["vecnormalize_path"], "rb") as src_file:
            with open(f"{log_dir}/vecnormalize.pkl", "wb") as dst_file:
                dst_file.write(src_file.read())

    write_config(
        log_dir,
        final_stage["env_params"],
        td3_params,
        total_timesteps,
        elapsed_time,
        args,
        curriculum_stages=stage_summaries,
    )


if __name__ == "__main__":
    main()
