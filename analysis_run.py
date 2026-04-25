import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
from stable_baselines3.common.results_plotter import ts2xy
matplotlib.use("Agg")   # lets matplotlib save figures without a GUI

import matplotlib.pyplot as plt

DEFAULT_LOG_ROOTS = ("./logs", "./logs_sac", "./logs_td3", "./logs_TD3")
ALGO_PARAM_KEYS = (
    ("ppo_params", "ppo"),
    ("sac_params", "sac"),
    ("td3_params", "td3"),
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log_dir",
        type=str,
        help="Path to a run directory, stage directory, or nested run path such as TD3 tensorboard folders."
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
    parser.add_argument(
        "--algo",
        choices=["auto", "ppo", "sac", "td3"],
        default="auto",
        help="Optional algorithm hint for monitor discovery."
    )
    parser.add_argument(
        "--compare_dirs",
        nargs="+",
        help="Optional list of run/stage paths to compare in shared reward/success/episode-length plots."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./comparison_plots",
        help="Directory for comparison plots when using --compare_dirs."
    )
    return parser.parse_args()


def find_config_path(start_path: Path) -> Path | None:
    for candidate in (start_path, *start_path.parents):
        config_path = candidate / "config.json"
        if config_path.exists():
            return config_path
    return None


def detect_algorithm(config: dict, selected_algo: str) -> str:
    if selected_algo != "auto":
        return selected_algo

    for key, algo_name in ALGO_PARAM_KEYS:
        if key in config:
            return algo_name
    return "auto"


def find_nearest_monitor_dir(start_path: Path, algo: str) -> Path | None:
    for candidate in (start_path, *start_path.parents):
        if algo == "td3":
            if (candidate / "monitor.csv").exists():
                return candidate
        else:
            if list(candidate.glob("monitor_*.csv")):
                return candidate
    return None


def get_td3_stage_dirs(run_path: Path, config: dict) -> list[Path]:
    stage_dirs = []
    seen = set()

    for stage in config.get("curriculum_stages", []):
        log_dir = stage.get("log_dir")
        if not log_dir:
            continue

        stage_dir = Path(log_dir)
        if not stage_dir.is_absolute():
            relative_parts = stage_dir.parts
            run_parts = run_path.parts
            overlap = next(
                (
                    idx
                    for idx in range(len(relative_parts))
                    if relative_parts[idx : idx + len(run_parts)] == run_parts
                ),
                None,
            )
            if overlap is not None:
                stage_dir = Path(*relative_parts[overlap:])
            else:
                stage_dir = run_path / stage_dir.name

        if (stage_dir / "monitor.csv").exists() and stage_dir not in seen:
            seen.add(stage_dir)
            stage_dirs.append(stage_dir)

    if stage_dirs:
        return stage_dirs

    for child in sorted(run_path.iterdir()):
        if child.is_dir() and (child / "monitor.csv").exists() and child not in seen:
            seen.add(child)
            stage_dirs.append(child)

    return stage_dirs


def resolve_run_dirs(log_dir: str, selected_algo: str) -> tuple[list[Path], str]:
    input_path = Path(log_dir)
    if not input_path.exists():
        for root in DEFAULT_LOG_ROOTS:
            candidate = Path(root) / log_dir
            if candidate.exists():
                input_path = candidate
                break
        else:
            raise FileNotFoundError(f"Could not find path: {log_dir}")

    if not input_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {input_path}")

    config_path = find_config_path(input_path)
    config = {}
    if config_path is not None:
        with open(config_path, encoding="utf-8") as file:
            config = json.load(file)

    algo = detect_algorithm(config, selected_algo)

    nearest_monitor_dir = find_nearest_monitor_dir(input_path, algo)
    if nearest_monitor_dir is not None:
        return [nearest_monitor_dir], algo

    if algo == "td3" or (config and "td3_params" in config):
        run_root = config_path.parent if config_path is not None else input_path
        stage_dirs = get_td3_stage_dirs(run_root, config)
        if stage_dirs:
            return stage_dirs, "td3"

    run_dirs = []
    if algo == "td3":
        run_dirs = [
            child for child in sorted(input_path.iterdir())
            if child.is_dir() and (child / "monitor.csv").exists()
        ]
    else:
        run_dirs = [
            child for child in sorted(input_path.iterdir())
            if child.is_dir() and list(child.glob("monitor_*.csv"))
        ]

    if run_dirs:
        return run_dirs, algo

    raise FileNotFoundError(f"Could not find monitor files under: {input_path}")


def load_monitor_files(log_dir: str, algo: str) -> pd.DataFrame:
    if algo == "td3":
        files = [os.path.join(log_dir, "monitor.csv")]
    else:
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


def build_run_label(run_dir: Path, algo: str) -> str:
    return f"{algo.upper()} - {run_dir.name}"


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
    ax.set_title("Success Rate During ", fontsize=14, pad=10)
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


def resolve_single_run(log_dir: str, selected_algo: str) -> tuple[Path, str]:
    run_dirs, algo = resolve_run_dirs(log_dir, selected_algo)
    if len(run_dirs) != 1:
        raise ValueError(f"Expected one resolved run for {log_dir}, got {len(run_dirs)}")
    return run_dirs[0], algo


def plot_metric_comparison(
    series_list: list[dict],
    metric_col: str,
    trend_col: str,
    ylabel: str,
    title: str,
    output_path: Path,
    window: int,
):
    fig, ax = plt.subplots(figsize=(11, 6))

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for idx, series in enumerate(series_list):
        color = colors[idx % len(colors)]
        x = series["df"]["cum_timesteps"]
        y = series["df"][metric_col]
        trend = series["df"][trend_col]
        label = series["label"]

        ax.plot(
            x,
            y,
            color=color,
            alpha=0.20,
            linewidth=1.2,
            label=f"{label} ({window}-ep rolling)",
        )
        ax.plot(
            x,
            trend,
            color=color,
            linewidth=3.0,
            label=f"{label} trend",
        )

    ax.set_xlabel("Cumulative Timesteps", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    if metric_col == "success_smooth":
        ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to: {output_path}")


def run_comparison(compare_dirs: list[str], selected_algo: str, window: int, output_dir: str):
    series_list = []
    trend_window = max(window * 3, 1)
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    for compare_dir in compare_dirs:
        run_dir, algo = resolve_single_run(compare_dir, selected_algo)
        df = load_monitor_files(str(run_dir), algo)
        df = infer_flags(df)
        df = add_rolling_metrics(df, window)
        df["reward_trend"] = df["reward_smooth"].rolling(trend_window, min_periods=1).mean()
        df["ep_len_trend"] = df["ep_len_smooth"].rolling(trend_window, min_periods=1).mean()
        if "success_smooth" in df.columns:
            df["success_trend"] = df["success_smooth"].rolling(trend_window, min_periods=1).mean()
        else:
            df["success_trend"] = 0.0

        series_list.append(
            {
                "df": df,
                "algo": algo,
                "run_dir": run_dir,
                "label": build_run_label(run_dir, algo),
            }
        )

    if any("success_smooth" not in series["df"].columns for series in series_list):
        raise ValueError("All compared runs must include termination_reason to plot success rate.")

    plot_metric_comparison(
        series_list,
        "success_smooth",
        "success_trend",
        "Success Rate",
        "Success Rate Comparison",
        output_dir_path / "comparison_success_rate.png",
        window,
    )
    plot_metric_comparison(
        series_list,
        "reward_smooth",
        "reward_trend",
        "Reward",
        "Reward Comparison",
        output_dir_path / "comparison_reward.png",
        window,
    )
    plot_metric_comparison(
        series_list,
        "ep_len_smooth",
        "ep_len_trend",
        "Episode Length (steps)",
        "Episode Length Comparison",
        output_dir_path / "comparison_episode_length.png",
        window,
    )
    
def main():
    args = parse_args()
    if args.compare_dirs:
        run_comparison(args.compare_dirs, args.algo, args.window, args.output_dir)
        return

    if not args.log_dir:
        raise ValueError("--log_dir is required unless --compare_dirs is used.")

    run_dirs, algo = resolve_run_dirs(args.log_dir, args.algo)

    print(f"Found {len(run_dirs)} run(s)")
    print(f"Algorithm: {algo}")

    for run_dir in run_dirs:
        print(f"\nProcessing: {run_dir}")

        try:
            df = load_monitor_files(str(run_dir), algo)
            df = infer_flags(df)
            df = add_rolling_metrics(df, args.window)

            plot_success_only(df, str(run_dir), args.window, args.save_fig)
            plot_reward(df, str(run_dir), args.window, args.save_fig)
            plot_episode_length(df, str(run_dir), args.window, args.save_fig)

        except Exception as e:
            print(f"[ERROR] Skipping {run_dir}: {e}")

if __name__ == "__main__":
    main()
