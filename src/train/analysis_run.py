import os
import glob
import argparse

import numpy as np
import pandas as pd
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
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(df["cum_timesteps"], df["reward_smooth"], label=f"Reward ({window}-ep smooth)")
    axes[0].set_ylabel("Reward")
    axes[0].set_title("Smoothed Episode Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["cum_timesteps"], df["ep_len_smooth"], label=f"Episode Length ({window}-ep smooth)")
    axes[1].set_xlabel("Cumulative Timesteps")
    axes[1].set_ylabel("Episode Length")
    axes[1].set_title("Smoothed Episode Length")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    out_path = os.path.join(log_dir, "analysis_reward_length.png")
    save_or_show(fig, out_path, save_fig)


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


def main():
    args = parse_args()

    df = load_monitor_files(args.log_dir)
    df = infer_flags(df)
    df = add_rolling_metrics(df, args.window)

    print_summary(df, args.window, args.log_dir)

    plot_reward_and_length(df, args.log_dir, args.window, args.save_fig)
    plot_outcome_rates(df, args.log_dir, args.window, args.save_fig)
    plot_termination_hist(df, args.log_dir, args.save_fig)


if __name__ == "__main__":
    main()