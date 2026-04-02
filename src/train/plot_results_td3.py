import os
import json
import sys
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.results_plotter import ts2xy

LOG_ROOT = "./logs"


def plot_run(run_path):
    # ----- load monitor CSV -----
    df = load_results(run_path)

    # ----- reward data -----
    x, y = ts2xy(df, "timesteps")
    reward_smooth = pd.Series(y).rolling(50, min_periods=1).mean()

    # ----- success rate -----
    if "termination_reason" in df.columns:
        success = (df["termination_reason"] == "GOAL_REACHED").astype(int)
        success_rate = success.rolling(50, min_periods=1).mean()
        success_x = x[:len(success_rate)]
    else:
        success_rate = []
        success_x = []

    # ----- episode length -----
    ep_len = df["l"]
    ep_len_smooth = ep_len.rolling(50, min_periods=1).mean()
    ep_x = x[:len(ep_len_smooth)]

    # ----- load config text -----
    with open(os.path.join(run_path, "config.json")) as f:
        config = json.load(f)

    env_text = json.dumps(config.get("env_params", {}), indent=2)

    if "td3_params" in config:
        algo_name = "TD3"
        algo_text = json.dumps(config["td3_params"], indent=2)
    elif "ppo_params" in config:
        algo_name = "PPO"
        algo_text = json.dumps(config["ppo_params"], indent=2)
    else:
        algo_name = "Unknown"
        algo_text = "N/A"

    timesteps_text = f"Total timesteps: {config.get('total_timesteps', 'N/A')}"
    time_text = f"Training time: {config.get('training_time_sec', 0):.1f} sec"

    text = f"ENV PARAMS\n{env_text}\n\n{algo_name} PARAMS\n{algo_text}\n\n{timesteps_text}\n{time_text}"

    run_name = os.path.basename(run_path)

    # =========================
    # FIGURE 1: REWARD
    # =========================
    plt.figure(figsize=(10, 6))
    plt.plot(x, reward_smooth, label="Reward (smoothed)")
    plt.xlabel("Timesteps")
    plt.ylabel("Reward")
    plt.title(f"{run_name} - Reward")
    plt.figtext(0.99, 0.01, text, horizontalalignment="right")
    plt.legend()
    reward_path = os.path.join(run_path, "reward_plot.png")
    plt.savefig(reward_path)
    plt.close()
    print("Saved reward plot to", reward_path)

    # =========================
    # FIGURE 2: EPISODE LENGTH
    # =========================
    plt.figure(figsize=(10, 6))
    plt.plot(ep_x, ep_len_smooth, label="Episode Length (smoothed)")
    plt.xlabel("Timesteps")
    plt.ylabel("Steps per Episode")
    plt.title(f"{run_name} - Episode Length")
    plt.figtext(0.99, 0.01, text, horizontalalignment="right")
    plt.legend()
    length_path = os.path.join(run_path, "episode_length_plot.png")
    plt.savefig(length_path)
    plt.close()
    print("Saved episode length plot to", length_path)

    # =========================
    # FIGURE 3: SUCCESS RATE
    # =========================
    if len(success_rate) > 0:
        plt.figure(figsize=(10, 6))
        plt.step(success_x, success_rate, where="post", label="Success Rate")
        plt.xlabel("Timesteps")
        plt.ylabel("Success Rate")
        plt.ylim(0, 1)
        plt.title(f"{run_name} - Success Rate")
        plt.figtext(0.99, 0.01, text, horizontalalignment="right")
        plt.legend()
        success_path = os.path.join(run_path, "success_rate_plot.png")
        plt.savefig(success_path)
        plt.close()
        print("Saved success rate plot to", success_path)


def main():
    if len(sys.argv) > 1:
        run = sys.argv[1]
        plot_run(os.path.join(LOG_ROOT, run))
    else:
        runs = sorted([d for d in os.listdir(LOG_ROOT) if d.startswith("run_")])
        for r in runs:
            plot_run(os.path.join(LOG_ROOT, r))


if __name__ == "__main__":
    main()