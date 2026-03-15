import argparse
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from src.envs.env1 import CarEnv


def make_env(num_random_walls, gui, seed):
    def _init():
        env = CarEnv(num_random_walls=num_random_walls, gui=gui)
        env.reset(seed=seed)
        return env

    return _init


def evaluate(args):
    env = DummyVecEnv([make_env(args.num_random_walls, args.gui, args.seed)])
    env = VecNormalize.load(args.vecnormalize_path, env)
    env.training = False
    env.norm_reward = False

    model = PPO.load(args.model_path, env=env)

    episode_rewards = []
    episode_lengths = []
    term_counts = {"GOAL_REACHED": 0, "COLLISION": 0, "TIME_LIMIT": 0, "UNKNOWN": 0}

    obs = env.reset()
    current_reward = 0.0
    current_length = 0

    episodes_finished = 0

    while episodes_finished < args.episodes:
        action, _ = model.predict(obs, deterministic=args.deterministic)
        obs, rewards, dones, infos = env.step(action)

        current_reward += float(rewards[0])
        current_length += 1

        if bool(dones[0]):
            info = infos[0] if infos else {}
            termination_reason = info.get("termination_reason", "UNKNOWN")
            if termination_reason not in term_counts:
                termination_reason = "UNKNOWN"

            term_counts[termination_reason] += 1
            episode_rewards.append(current_reward)
            episode_lengths.append(current_length)

            episodes_finished += 1
            current_reward = 0.0
            current_length = 0

    env.close()

    success_rate = term_counts["GOAL_REACHED"] / args.episodes
    collision_rate = term_counts["COLLISION"] / args.episodes
    timeout_rate = term_counts["TIME_LIMIT"] / args.episodes

    results = {
        "episodes": args.episodes,
        "model_path": args.model_path,
        "vecnormalize_path": args.vecnormalize_path,
        "deterministic": args.deterministic,
        "seed": args.seed,
        "num_random_walls": args.num_random_walls,
        "success_rate": success_rate,
        "collision_rate": collision_rate,
        "timeout_rate": timeout_rate,
        "mean_episode_reward": float(np.mean(episode_rewards)),
        "std_episode_reward": float(np.std(episode_rewards)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "std_episode_length": float(np.std(episode_lengths)),
        "termination_counts": term_counts,
    }

    print("=== Evaluation Results ===")
    print(f"Episodes: {results['episodes']}")
    print(f"Deterministic policy: {results['deterministic']}")
    print(f"Success rate: {results['success_rate']:.2%}")
    print(f"Collision rate: {results['collision_rate']:.2%}")
    print(f"Timeout rate: {results['timeout_rate']:.2%}")
    print(
        f"Mean episode reward: {results['mean_episode_reward']:.3f} +/- {results['std_episode_reward']:.3f}"
    )
    print(
        f"Mean episode length: {results['mean_episode_length']:.2f} +/- {results['std_episode_length']:.2f}"
    )
    print(f"Termination counts: {results['termination_counts']}")

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved eval metrics to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO policy.")
    parser.add_argument(
        "--episodes", type=int, default=100, help="Number of eval episodes."
    )
    parser.add_argument(
        "--model-path", type=str, default="ppo_car_final", help="Path to PPO model."
    )
    parser.add_argument(
        "--vecnormalize-path",
        type=str,
        default="vecnormalize.pkl",
        help="Path to saved VecNormalize statistics.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Environment seed.")
    parser.add_argument(
        "--num-random-walls",
        type=int,
        default=15,
        help="Number of random walls in evaluation environment.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic policy actions.",
    )
    parser.add_argument(
        "--gui",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run PyBullet with GUI enabled.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
