import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from stable_baselines3.common.monitor import load_results
from stable_baselines3.common.results_plotter import ts2xy

DEFAULT_LOG_ROOTS = ("./logs", "./logs_sac", "./logs_td3", "./logs_TD3")
ALGO_PARAM_KEYS = (
    ("ppo_params", "PPO"),
    ("sac_params", "SAC"),
    ("td3_params", "TD3"),
)
SMOOTHING_WINDOW = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate reward, episode length, and success-rate plots for PPO, SAC, and TD3 runs."
    )
    parser.add_argument(
        "run",
        nargs="?",
        help="Run directory name or path. If omitted, plots every detected run under the known log roots.",
    )
    parser.add_argument(
        "--log-roots",
        nargs="+",
        default=list(DEFAULT_LOG_ROOTS),
        help="Directories to search for runs. Defaults to ./logs ./logs_sac ./logs_td3 ./logs_TD3",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=SMOOTHING_WINDOW,
        help="Rolling window size for smoothing.",
    )
    return parser.parse_args()


def discover_run_dirs(log_roots):
    run_dirs = []
    seen = set()

    for root in log_roots:
        root_path = Path(root)
        if not root_path.is_dir():
            continue

        for child in sorted(root_path.iterdir()):
            if not child.is_dir():
                continue

            if child.name in seen:
                continue

            if not (child / "config.json").exists():
                continue

            seen.add(child.name)
            run_dirs.append(child)

    return run_dirs


def resolve_run_path(run, log_roots):
    run_path = Path(run)
    if run_path.is_dir():
        return run_path

    for root in log_roots:
        candidate = Path(root) / run
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(f"Could not find run '{run}' in: {', '.join(log_roots)}")


def detect_algorithm(config):
    for key, algo_name in ALGO_PARAM_KEYS:
        if key in config:
            return algo_name, config[key]
    return "Unknown", {}


def build_metadata_text(config):
    algo_name, algo_params = detect_algorithm(config)
    env_text = json.dumps(config.get("env_params", {}), indent=2)
    algo_text = json.dumps(algo_params, indent=2)
    timesteps_text = f"Total timesteps: {config.get('total_timesteps', 'N/A')}"
    training_time = config.get("training_time_sec", 0)
    time_text = f"Training time: {training_time:.1f} sec" if isinstance(training_time, (int, float)) else f"Training time: {training_time}"

    return (
        f"ENV PARAMS\n{env_text}\n\n"
        f"{algo_name} PARAMS\n{algo_text}\n\n"
        f"{timesteps_text}\n{time_text}"
    )


def find_config_path(start_path):
    for candidate in (start_path, *start_path.parents):
        config_path = candidate / "config.json"
        if config_path.exists():
            return config_path
    raise FileNotFoundError(f"Could not find config.json for {start_path}")


def find_monitor_dir(start_path):
    for candidate in (start_path, *start_path.parents):
        if (candidate / "monitor.csv").exists():
            return candidate
    return None


def get_stage_dirs(run_path, config):
    stage_dirs = []
    seen = set()

    for stage in config.get("curriculum_stages", []):
        log_dir = stage.get("log_dir")
        if not log_dir:
            continue

        stage_dir = Path(log_dir)
        if not stage_dir.is_absolute():
            try:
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
            except (TypeError, ValueError):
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


def make_plot_with_text(run_path, plot_fn, output_name, metadata_text):
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_fn(ax)
    fig.text(
        0.77,
        0.5,
        metadata_text,
        ha="left",
        va="center",
        fontsize=9,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="0.8"),
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.75, 1.0))

    output_path = run_path / output_name
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {output_path}")


def plot_single_run(run_path, config_path, window):
    run_path = Path(run_path)
    df = load_results(str(run_path))

    x, y = ts2xy(df, "timesteps")
    reward_smooth = pd.Series(y).rolling(window, min_periods=1).mean()

    ep_len = pd.Series(df["l"])
    ep_len_smooth = ep_len.rolling(window, min_periods=1).mean()
    ep_x = x[: len(ep_len_smooth)]

    success_rate = None
    success_x = None
    if "termination_reason" in df.columns:
        success = (df["termination_reason"].astype(str).str.upper() == "GOAL_REACHED").astype(int)
        success_rate = success.rolling(window, min_periods=1).mean()
        success_x = x[: len(success_rate)]

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    algo_name, _ = detect_algorithm(config)
    run_name = run_path.name
    metadata_text = build_metadata_text(config)

    make_plot_with_text(
        run_path,
        lambda ax: (
            ax.plot(x, reward_smooth, label=f"Reward ({window}-episode mean)"),
            ax.set_xlabel("Timesteps"),
            ax.set_ylabel("Reward"),
            ax.set_title(f"{run_name} - {algo_name} Reward"),
            ax.grid(True, alpha=0.3),
            ax.legend(),
        ),
        "reward_plot.png",
        metadata_text,
    )

    make_plot_with_text(
        run_path,
        lambda ax: (
            ax.plot(ep_x, ep_len_smooth, label=f"Episode Length ({window}-episode mean)"),
            ax.set_xlabel("Timesteps"),
            ax.set_ylabel("Steps per Episode"),
            ax.set_title(f"{run_name} - {algo_name} Episode Length"),
            ax.grid(True, alpha=0.3),
            ax.legend(),
        ),
        "episode_length_plot.png",
        metadata_text,
    )

    if success_rate is not None:
        make_plot_with_text(
            run_path,
            lambda ax: (
                ax.step(success_x, success_rate, where="post", label=f"Success Rate ({window}-episode mean)"),
                ax.set_xlabel("Timesteps"),
                ax.set_ylabel("Success Rate"),
                ax.set_ylim(0, 1),
                ax.set_title(f"{run_name} - {algo_name} Success Rate"),
                ax.grid(True, alpha=0.3),
                ax.legend(),
            ),
            "success_rate_plot.png",
            metadata_text,
        )
    else:
        print(f"Skipped success-rate plot for {run_path} because termination_reason is missing.")


def plot_run(run_path, window):
    run_path = Path(run_path)
    config_path = find_config_path(run_path)

    direct_monitor_dir = find_monitor_dir(run_path)
    if direct_monitor_dir is not None:
        plot_single_run(direct_monitor_dir, config_path, window)
        return

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    stage_dirs = get_stage_dirs(config_path.parent, config)
    if stage_dirs:
        for stage_dir in stage_dirs:
            plot_single_run(stage_dir, config_path, window)
        return

    raise FileNotFoundError(f"Could not find monitor.csv for {run_path}")


def main():
    args = parse_args()
    log_roots = args.log_roots

    if args.run:
        run_dirs = [resolve_run_path(args.run, log_roots)]
    else:
        run_dirs = discover_run_dirs(log_roots)

    if not run_dirs:
        raise FileNotFoundError(f"No run directories found in: {', '.join(log_roots)}")

    for run_dir in run_dirs:
        try:
            plot_run(run_dir, args.window)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Skipping {run_dir}: {exc}")


if __name__ == "__main__":
    main()
