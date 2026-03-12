import os
import json
import sys
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.results_plotter import ts2xy

LOG_ROOT = "./logs"


def plot_run(run_path):

    df = load_results(run_path)

    # reward
    x, y = ts2xy(df, "timesteps")
    reward_smooth = pd.Series(y).rolling(50).mean()

    # success rate
    success = (df["termination_reason"] == "GOAL_REACHED").astype(int)
    success_rate = success.rolling(50).mean()

    # episode length
    ep_len = df["l"]
    ep_len_smooth = ep_len.rolling(50).mean()

    with open(os.path.join(run_path, "config.json")) as f:
        config = json.load(f)

    plt.figure(figsize=(10,6))

    plt.plot(x, reward_smooth, label="Reward (smoothed)")
    plt.plot(x[:len(success_rate)], success_rate, label="Success Rate")

    # NEW: episode length
    plt.plot(x[:len(ep_len_smooth)], ep_len_smooth, label="Episode Length")

    plt.xlabel("Timesteps")
    plt.ylabel("Value")
    plt.title(os.path.basename(run_path))

    env_text = json.dumps(config["env_params"], indent=2)
    ppo_text = json.dumps(config["ppo_params"], indent=2)
    timesteps_text = f"Total timesteps: {config.get('total_timesteps', 'N/A')}"
    time_text = f"Training time: {config.get('training_time_sec', 0):.1f} sec"

    text = f"ENV PARAMS\n{env_text}\n\nPPO PARAMS\n{ppo_text}\n\n{timesteps_text}\n{time_text}"
    plt.figtext(0.99, 0.01, text, horizontalalignment="right")

    plt.legend()

    save_path = os.path.join(run_path, "training_plot.png")
    plt.savefig(save_path)
    plt.close()

    print("Saved plot to", save_path)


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