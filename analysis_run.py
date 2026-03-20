import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib
from stable_baselines3.common.results_plotter import ts2xy
matplotlib.use("Agg")   # lets matplotlib save figures without a GUI

import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log_dir",
        type=str,
        required=True,
        help="Path to a training run directory containing monitor_*.csv"
    )
    parser.add_argument(
        "--window",
        type=int,
        default=100,
        help="Rolling window size for smoothing"
    )
    parser.add_argument(
        "--save_fig",
        action="store_true",
        help="Save figures to disk instead of only showing them"
    )
    return parser.parse_args()


def load_monitor_files(log_dir: str) -> pd.DataFrame:
    pattern = os.path.join(log_dir, "monitor_*.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No monitor files found under: {log_dir}")

    dfs = []
    for f in files:
        # SB3 Monitor CSV usually has first line as metadata comment
        df = pd.read_csv(f, skiprows=1)
        df["source_file"] = os.path.basename(f)
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)
    if "t" in data.columns:
        data = data.sort_values("t").reset_index(drop=True)
    # Defensive cleanup
    data = data.dropna(subset=["r", "l"])
    data = data.reset_index(drop=True)

    return data


def infer_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build success / collision / timeout flags from termination_reason.
    Adjust the matching rules below if your env uses different strings.
    """
    df = df.copy()

    if "termination_reason" not in df.columns:
        print("[WARN] 'termination_reason' column not found. "
              "Success/collision/timeout analysis will be skipped.")
        df["termination_reason"] = "UNKNOWN"

    reason_str = df["termination_reason"].astype(str).str.upper()

    # You can expand these sets depending on your enum/string names
    success_keywords = {
        "GOAL_REACHED", "SUCCESS", "REACHED_GOAL"
    }
    collision_keywords = {
        "COLLISION", "CRASH", "HIT_WALL", "HIT_OBSTACLE"
    }
    timeout_keywords = {
        "TIMEOUT", "MAX_STEPS", "STEP_LIMIT", "TRUNCATED"
    }

    df["success"] = reason_str.isin(success_keywords).astype(int)
    df["collision"] = reason_str.isin(collision_keywords).astype(int)
    df["timeout"] = reason_str.isin(timeout_keywords).astype(int)

    return df


def add_rolling_metrics(df: pd.DataFrame, window: int) -> pd.DataFrame:
    df = df.copy()

    df["episode_idx"] = np.arange(len(df))

    try:
        x, _ = ts2xy(df, "timesteps")
        df["cum_timesteps"] = x
    except Exception as e:
        print("[WARN] Falling back to cumsum timesteps:", e)
        df["cum_timesteps"] = df["l"].cumsum()

    df["reward_smooth"] = df["r"].rolling(window, min_periods=1).mean()
    df["ep_len_smooth"] = df["l"].rolling(window, min_periods=1).mean()

    if "success" in df.columns:
        df["success_smooth"] = df["success"].rolling(window, min_periods=1).mean()
        df["collision_smooth"] = df["collision"].rolling(window, min_periods=1).mean()
        df["timeout_smooth"] = df["timeout"].rolling(window, min_periods=1).mean()

    return df


def print_summary(df: pd.DataFrame, window: int, log_dir: str):
    run_name = os.path.basename(os.path.normpath(log_dir))

    print("\n========== RUN SUMMARY ==========")

    print(f"Run: {run_name}")
    print(f"Directory: {log_dir}")
    print(f"Total episodes: {len(df)}")
    print(f"Total timesteps (from monitor episode lengths): {int(df['l'].sum())}")
    print(f"Mean reward: {df['r'].mean():.3f}")
    print(f"Mean episode length: {df['l'].mean():.3f}")

    if "success" in df.columns:
        print(f"Overall success rate:   {df['success'].mean():.4f}")
        print(f"Overall collision rate: {df['collision'].mean():.4f}")
        print(f"Overall timeout rate:   {df['timeout'].mean():.4f}")

        tail = min(window, len(df))
        print(f"\nLast-{tail}-episode success rate:   {df['success'].tail(tail).mean():.4f}")
        print(f"Last-{tail}-episode collision rate: {df['collision'].tail(tail).mean():.4f}")
        print(f"Last-{tail}-episode timeout rate:   {df['timeout'].tail(tail).mean():.4f}")

    if "termination_reason" in df.columns:
        print("\nTermination reason counts:")
        print(df["termination_reason"].value_counts(dropna=False))

        print("\nTermination reason proportions:")
        print(df["termination_reason"].value_counts(normalize=True, dropna=False))

    print("=================================\n")


def save_or_show(fig, path: str | None, save_fig: bool):
    if save_fig and path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to: {path}")
    else:
        plt.show()

def plot_reward_and_length(df: pd.DataFrame, log_dir: str, window: int, save_fig: bool):
    x = df["cum_timesteps"]
    trend_window = max(window * 3, 1)

    reward_trend = df["reward_smooth"].rolling(trend_window, min_periods=1).mean()
    len_trend = df["ep_len_smooth"].rolling(trend_window, min_periods=1).mean()

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Reward plot
    axes[0].plot(
        x, df["reward_smooth"],
        alpha=0.20, linewidth=1.2,
        label=f"{window}-episode rolling reward"
    )
    axes[0].plot(
        x, reward_trend,
        linewidth=3.0,
        label=f"{trend_window}-episode reward trend"
    )
    axes[0].set_ylabel("Episode Reward", fontsize=12)
    axes[0].set_title("Reward Over Time", fontsize=13)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=10)

    final_reward = reward_trend.iloc[-1]
    axes[0].text(
        0.98, 0.08,
        f"Final reward trend: {final_reward:.3f}",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round", alpha=0.1)
    )

    # Episode length plot
    axes[1].plot(
        x, df["ep_len_smooth"],
        alpha=0.20, linewidth=1.2,
        label=f"{window}-episode rolling length"
    )
    axes[1].plot(
        x, len_trend,
        linewidth=3.0,
        label=f"{trend_window}-episode length trend"
    )
    axes[1].set_xlabel("Cumulative Timesteps", fontsize=12)
    axes[1].set_ylabel("Episode Length", fontsize=12)
    axes[1].set_title("Episode Length Over Time", fontsize=13)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=10)

    final_len = len_trend.iloc[-1]
    axes[1].text(
        0.98, 0.08,
        f"Final length trend: {final_len:.1f}",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round", alpha=0.1)
    )

    fig.tight_layout()

    out_path = os.path.join(log_dir, "analysis_reward_length1.png")
    save_or_show(fig, out_path, save_fig)
    plt.close(fig)

def plot_outcome_rates(df: pd.DataFrame, log_dir: str, window: int, save_fig: bool):
    needed = {"success_smooth", "collision_smooth", "timeout_smooth"}
    if not needed.issubset(df.columns):
        print("[WARN] Outcome rate columns not available, skipping rate plot.")
        return

    fig = plt.figure(figsize=(10, 5))
    plt.plot(df["cum_timesteps"], df["success_smooth"], label="Success Rate")
    plt.plot(df["cum_timesteps"], df["collision_smooth"], label="Collision Rate")
    plt.plot(df["cum_timesteps"], df["timeout_smooth"], label="Timeout Rate")
    plt.xlabel("Cumulative Timesteps")
    plt.ylabel("Rate")
    plt.title(f"Outcome Rates ({window}-episode rolling)")
    plt.ylim(-0.02, 1.02)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(log_dir, "analysis_outcome_rates.png")
    save_or_show(fig, out_path, save_fig)


def plot_termination_hist(df: pd.DataFrame, log_dir: str, save_fig: bool):
    if "termination_reason" not in df.columns:
        print("[WARN] termination_reason not found, skipping histogram.")
        return

    counts = df["termination_reason"].astype(str).value_counts()

    fig = plt.figure(figsize=(10, 5))
    plt.bar(counts.index, counts.values)
    plt.title("Termination Reason Distribution")
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    out_path = os.path.join(log_dir, "analysis_termination_hist.png")
    save_or_show(fig, out_path, save_fig)

def plot_success_only(df: pd.DataFrame, log_dir: str, window: int, save_fig: bool):
    if "success_smooth" not in df.columns:
        print("[WARN] Success column not available, skipping success-only plot.")
        return

    x = df["cum_timesteps"]
    trend_window = max(window * 3, 1)
    success_trend = df["success_smooth"].rolling(trend_window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.plot(x, df["success_smooth"], alpha=0.20, linewidth=1.2, label=f"{window}-episode rolling success")
    ax.plot(x, success_trend, linewidth=3.2, label=f"{trend_window}-episode trend")

    ax.set_xlabel("Cumulative Timesteps", fontsize=12)
    ax.set_ylabel("Success Rate", fontsize=12)
    ax.set_title("Success Rate During Training", fontsize=14, pad=10)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=10)

    final_val = success_trend.iloc[-1]
    ax.text(
        0.98, 0.08,
        f"Final success trend: {final_val:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round", alpha=0.1)
    )

    fig.tight_layout()

    out_path = os.path.join(log_dir, "report_success_only1.png")
    save_or_show(fig, out_path, save_fig)
    plt.close(fig)

def plot_episode_length(df: pd.DataFrame, log_dir: str, window: int, save_fig: bool):
    x = df["cum_timesteps"]
    trend_window = max(window * 3, 1)

    len_trend = df["ep_len_smooth"].rolling(trend_window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # faint rolling
    ax.plot(
        x, df["ep_len_smooth"],
        alpha=0.20, linewidth=1.2,
        label=f"{window}-episode rolling length"
    )

    # strong trend
    ax.plot(
        x, len_trend,
        linewidth=3.2,
        label=f"{trend_window}-episode trend"
    )

    ax.set_xlabel("Cumulative Timesteps", fontsize=12)
    ax.set_ylabel("Episode Length (steps)", fontsize=12)
    ax.set_title("Episode Length During Training", fontsize=14)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=10)

    final_len = len_trend.iloc[-1]
    ax.text(
        0.98, 0.08,
        f"Final length trend: {final_len:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round", alpha=0.1)
    )

    fig.tight_layout()

    out_path = os.path.join(log_dir, "report_episode_length.png")
    save_or_show(fig, out_path, save_fig)
    plt.close(fig)

def plot_reward(df: pd.DataFrame, log_dir: str, window: int, save_fig: bool):
    x = df["cum_timesteps"]
    trend_window = max(window * 3, 1)

    reward_trend = df["reward_smooth"].rolling(trend_window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.plot(
        x, df["reward_smooth"],
        alpha=0.20, linewidth=1.2,
        label=f"{window}-episode rolling reward"
    )

    ax.plot(
        x, reward_trend,
        linewidth=3.2,
        label=f"{trend_window}-episode trend"
    )

    ax.set_xlabel("Cumulative Timesteps", fontsize=12)
    ax.set_ylabel("Reward", fontsize=12)
    ax.set_title("Reward During Training", fontsize=14)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=10)

    final_val = reward_trend.iloc[-1]
    ax.text(
        0.98, 0.08,
        f"Final reward trend: {final_val:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round", alpha=0.1)
    )

    fig.tight_layout()

    out_path = os.path.join(log_dir, "report_reward.png")
    save_or_show(fig, out_path, save_fig)
    plt.close(fig)
    
def main():
    args = parse_args()

    # find all subdirectories inside ./logs
    run_dirs = [
        os.path.join(args.log_dir, d)
        for d in os.listdir(args.log_dir)
        if os.path.isdir(os.path.join(args.log_dir, d))
    ]

    # if no subdirs → treat as single run
    if len(run_dirs) == 0:
        run_dirs = [args.log_dir]

    print(f"Found {len(run_dirs)} run(s)")

    for run_dir in run_dirs:
        print(f"\nProcessing: {run_dir}")

        try:
            df = load_monitor_files(run_dir)
            df = infer_flags(df)
            df = add_rolling_metrics(df, args.window)

            plot_success_only(df, run_dir, args.window, True)
            plot_reward(df, run_dir, args.window, True)
            plot_episode_length(df, run_dir, args.window, True)

        except Exception as e:
            print(f"[ERROR] Skipping {run_dir}: {e}")

if __name__ == "__main__":
    main()