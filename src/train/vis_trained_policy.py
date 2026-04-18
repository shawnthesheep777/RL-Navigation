# vis_trained_policy.py
# Script to visualize a trained CarEnv policy from a specific run

import os
import argparse
import time
import re
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.env1 import CarEnv

ALGORITHMS = {
    "ppo": {
        "class": PPO,
        "final_model": "ppo_car_final.zip",
        "fallback_model": "ppo_car_final",
    },
    "sac": {
        "class": SAC,
        "final_model": "sac_car_final.zip",
        "fallback_model": "sac_car_final",
    },
    "td3": {
        "class": TD3,
        "final_model": "td3_car_final.zip",
        "fallback_model": "td3_car_final",
    },
}

def make_env(env_params):
    """Factory to create a single CarEnv instance wrapped in DummyVecEnv."""
    def _init():
        env = CarEnv(gui=True, **env_params)
        return env
    return _init

def infer_algo(config: dict, model_path: str | None) -> str:
    if model_path:
        name = os.path.basename(model_path).lower()
        for algo in ALGORITHMS:
            if name.startswith(f"{algo}_") or f"/{algo}_" in model_path.lower():
                return algo

    for algo in ALGORITHMS:
        if f"{algo}_params" in config:
            return algo

    raise ValueError("Could not infer algorithm. Pass --algo ppo, --algo sac, or --algo td3.")


def latest_nonempty_vecnormalize(run_path: str) -> str | None:
    checkpoint_dir = os.path.join(run_path, "checkpoints")
    if not os.path.isdir(checkpoint_dir):
        return None

    candidates = []
    for name in os.listdir(checkpoint_dir):
        match = re.fullmatch(r"vecnormalize_(\d+)\.pkl", name)
        if not match:
            continue

        path = os.path.join(checkpoint_dir, name)
        if os.path.getsize(path) > 0:
            candidates.append((int(match.group(1)), path))

    if not candidates:
        return None

    return max(candidates)[1]


def main(
    run_label: str,
    model_path: str | None = None,
    vecnormalize_path: str | None = None,
    algo: str = "auto",
    log_root: str = "./logs",
):
    run_path = os.path.join(log_root, run_label)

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

    # Load normalization statistics. For checkpoint visualization, pass the
    # matching checkpoints/vecnormalize_<timesteps>.pkl file with --vecnormalize.
    vecnormalize_file = vecnormalize_path or os.path.join(run_path, "vecnormalize.pkl")
    if vecnormalize_path is None and os.path.exists(vecnormalize_file) and os.path.getsize(vecnormalize_file) == 0:
        fallback_vecnormalize_file = latest_nonempty_vecnormalize(run_path)
        if fallback_vecnormalize_file is not None:
            print(f"VecNormalize file {vecnormalize_file} is empty; using {fallback_vecnormalize_file}.")
            vecnormalize_file = fallback_vecnormalize_file

    if not os.path.exists(vecnormalize_file):
        raise FileNotFoundError(f"VecNormalize file {vecnormalize_file} not found.")
    if os.path.getsize(vecnormalize_file) == 0:
        raise EOFError(f"VecNormalize file {vecnormalize_file} is empty.")

    env = VecNormalize.load(vecnormalize_file, env)
    env.training = False
    env.norm_reward = False

    # Load trained model. For checkpoint visualization, pass the matching
    # checkpoints/<algo>_car_<timesteps>_steps.zip file with --model.
    selected_algo = infer_algo(config, model_path) if algo == "auto" else algo
    if selected_algo not in ALGORITHMS:
        raise ValueError(f"Unsupported algorithm '{selected_algo}'. Choose from: {', '.join(ALGORITHMS)}.")

    algo_info = ALGORITHMS[selected_algo]
    model_file = model_path or os.path.join(run_path, algo_info["final_model"])
    if model_path is None and not os.path.exists(model_file):
        model_file = os.path.join(run_path, algo_info["fallback_model"])  # fallback
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file {model_file} not found.")
    model = algo_info["class"].load(model_file, env=env, device="cpu")

    print(f"Loaded {selected_algo.upper()} model from {model_file}. Running evaluation...")
    print(f"Loaded VecNormalize from {vecnormalize_file}.")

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
    parser.add_argument(
        "--log-root",
        type=str,
        default="./logs",
        help="Directory containing run folders. Use ./logs_td3 for TD3 runs.",
    )
    parser.add_argument(
        "--algo",
        choices=["auto", "ppo", "sac", "td3"],
        default="auto",
        help="Algorithm used by the checkpoint. Defaults to auto-detect from config/model filename.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional checkpoint path, e.g. logs/<run>/checkpoints/sac_car_3200000_steps.zip",
    )
    parser.add_argument(
        "--vecnormalize",
        type=str,
        default=None,
        help="Optional VecNormalize checkpoint path, e.g. logs/<run>/checkpoints/vecnormalize_3200000.pkl",
    )
    args = parser.parse_args()

    main(
        args.run,
        model_path=args.model,
        vecnormalize_path=args.vecnormalize,
        algo=args.algo,
        log_root=args.log_root,
    )
