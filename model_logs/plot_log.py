from typing import Tuple, List, Optional, Dict
import numpy as np
import csv
import os
import re
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def _ensure_parent_dir(path: str) -> str:
    path = os.path.normpath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path

def running_average(points, window_size=50):
    if len(points) < window_size:
        return np.array(points)
    return np.convolve(points, np.ones(window_size)/window_size, mode='valid')

def smooth_curve(points, factor=0.9):
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(previous * factor + point * (1 - factor))
        else:
            smoothed_points.append(point)
    return smoothed_points

def _extract_hyperparam_value(filename: str, key: str) -> str:
    pattern = re.compile(rf"_{key}_([a-zA-Z0-9\.-]+)(?:_|s\d|\.)")
    match = pattern.search(filename)
    if match:
        return match.group(1)
    return "default"

def _group_files(log_paths: List[str]) -> Dict[str, List[str]]:
    known_keys = [
        "gamma", "lr", "batch", "hidden", "sync", 
        "update_freq", "cap", "eps", "SuperModel"
    ]
    
    groups = defaultdict(list)
    baselines = []

    for path in log_paths:
        filename = os.path.basename(path)
        if "baseline" in filename.lower():
            baselines.append(path)
            groups["baseline"].append(path)
            continue 

        assigned = False
        for key in known_keys:
            if f"_{key}_" in filename or filename.startswith(f"{key}_"):
                groups[key].append(path)
                assigned = True
                break
        
        if not assigned:
            groups["misc"].append(path)

    if baselines and "SuperModel" in groups:
        for b_path in baselines:
            if b_path not in groups["SuperModel"]:
                groups["SuperModel"].append(b_path)

    return groups

# ---------------------------------------------------------
# Tabular Output & CSV Saving
# ---------------------------------------------------------

def print_average_table(log_paths: List[str], metric: str = "Avg_Loss", save_dir: str = "model_logs"):
    groups = _group_files(log_paths)
    
    rows = []
    for group_key, paths in groups.items():
        for path in paths:
            if not os.path.exists(path):
                continue
            
            values = []
            try:
                with open(path, 'r') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        try:
                            val = float(row.get(metric, 0.0))
                            values.append(val)
                        except ValueError:
                            continue
            except Exception:
                continue

            if not values:
                continue
            
            avg_val = np.mean(values)
            
            filename = os.path.basename(path)

            if "baseline" in filename.lower():
                val_label = "Baseline"
            elif group_key == "misc":
                val_label = filename.replace(".csv", "")[:20]
            else:
                val_label = _extract_hyperparam_value(filename, group_key)
                if group_key.lower() == "supermodel" and val_label in ["log", "default"]:
                    val_label = "Proposed"

            row_data = (group_key.capitalize(), val_label, avg_val)
            if row_data not in rows:
                rows.append(row_data)

    def sort_key(item):
        group, val, _, _ = item
        try:
            sort_val = float(val)
        except ValueError:
            sort_val = val
        return (group, sort_val)

    rows.sort(key=lambda x: (x[0], x[1]))

    header = f"{'Hyperparameter':<15} | {'Value':<20} | {'Avg ' + metric:<15}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    
    for group, val, avg in rows:
        print(f"{group:<15} | {str(val):<20} | {avg:<15.4f}")
    
    print("=" * len(header) + "\n")

    os.makedirs(save_dir, exist_ok=True)
    csv_filename = f"average_{metric}_stats.csv"
    csv_path = os.path.join(save_dir, csv_filename)
    
    try:
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Hyperparameter", "Value", f"Average_{metric}"])
            for group, val, avg in rows:
                writer.writerow([group, val, f"{avg:.4f}"])
        print(f"Stats saved to: {csv_path}")
    except Exception as e:
        print(f"Failed to save stats CSV: {e}")


# ---------------------------------------------------------
# Plotting Core
# ---------------------------------------------------------

def _plot_epsilon_curve(save_path:str, fp='epsilon_decay_15k.csv'):
    if not os.path.exists(fp):
        return
    df = pd.read_csv(fp, skiprows=1)
    plt.figure(figsize=(10, 6))
    plt.plot(df['Global_Step'], df['Epsilon'], label='Epsilon Decay', color='blue')
    plt.title('Epsilon Decay over Global Steps')
    plt.xlabel('Global Steps')
    plt.ylabel('Epsilon')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved plot: {save_path}")

def _plot_single_group(log_paths: List[str], save_path: str, metric: str, title_suffix: str):
    if not log_paths:
        return

    # Use subplots to allow for dual-axis (epsilon) if needed
    fig, ax1 = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(log_paths)))

    exp_key = title_suffix.lower() 
    WINDOW_SIZE = 250   
    SMOOTH_FACTOR = 0.9 

    # --- Setup Secondary Axis for Epsilon (Only for SuperModel) ---
    plot_epsilon = (exp_key == "supermodel")
    ax2 = None
    if plot_epsilon:
        ax2 = ax1.twinx()
        ax2.set_ylabel("Epsilon", color="tab:red", fontsize=10)
        ax2.tick_params(axis='y', labelcolor="tab:red")
    
    epsilon_plotted = False

    for idx, path in enumerate(sorted(log_paths)):
        if not os.path.exists(path):
            continue
            
        episodes = []
        values = []
        epsilons = []
        
        try:
            with open(path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        ep = int(row.get("Episode", 0))
                        val = float(row.get(metric, 0.0))
                        episodes.append(ep)
                        values.append(val)
                        
                        # Capture Epsilon if we are in SuperModel mode
                        if plot_epsilon and not epsilon_plotted:
                            if "Epsilon" in row:
                                epsilons.append(float(row["Epsilon"]))
                    except ValueError:
                        continue
        except Exception:
            continue

        if not episodes:
            continue

        filename = os.path.basename(path)
        
        if "baseline" in filename.lower():
            label = "Baseline"
            line_style = '--'
            color = 'black'
            linewidth = 2.5
        else:
            val_str = _extract_hyperparam_value(filename, exp_key)
            label = f"{exp_key}={val_str}" if val_str != "default" else filename.replace(".csv", "")
            if exp_key == "supermodel" and val_str in ["default", "log"]:
                label = "Proposed"
            
            line_style = '-'
            color = colors[idx]
            linewidth = 2

        # 1. Plot Metric (Left Axis)
        rolled_values = running_average(values, window_size=WINDOW_SIZE)
        final_values = smooth_curve(rolled_values, factor=SMOOTH_FACTOR)
        
        if len(episodes) >= WINDOW_SIZE:
            final_episodes = episodes[WINDOW_SIZE-1:]
            ax1.plot(final_episodes, final_values, color=color, label=label, linewidth=linewidth, linestyle=line_style)

        # 2. Plot Epsilon (Right Axis) - Only once, using the non-baseline file
        if plot_epsilon and not epsilon_plotted and epsilons and "baseline" not in filename.lower():
            ax2.plot(episodes, epsilons, color="tab:red", linestyle=":", label="Epsilon", alpha=0.5, linewidth=1.5)
            epsilon_plotted = True

    ax1.set_title(f"{metric} vs Episode ({title_suffix})")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel(metric)
    
    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    if ax2:
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    else:
        ax1.legend(loc='upper left')

    ax1.grid(True, alpha=0.3)
    
    _ensure_parent_dir(f"{save_path}_{metric}.png")
    plt.savefig(f"{save_path}_{metric}.png", dpi=200)
    plt.close()
    print(f"Saved plot: {save_path}_{metric}.png")

# ---------------------------------------------------------
# Main Interfaces
# ---------------------------------------------------------

def plot_training_curves(log_paths: List[str], save_path: str = "comparison_plot.png", metric: str = "Return"):
    groups = _group_files(log_paths)
    if len(groups) == 1:
        key = list(groups.keys())[0]
        _plot_single_group(groups[key], save_path, metric, key.capitalize())
    else:
        base_name = save_path.replace(".png", "")
        for key, paths in groups.items():
            current_save_path = f"{base_name}_{key}.png"
            _plot_single_group(paths, current_save_path, metric, key.capitalize())
    
    # Also save the pure epsilon decay plot if the CSV exists
    if os.path.exists('epsilon_decay_15k.csv'):
        _plot_epsilon_curve(save_path="model_logs/epsilon_decay_plot.png")
        
    print_average_table(log_paths, metric=metric)


def plot_evaluation_curves(log_paths: List[str], save_path: str = "evaluation_plot.png", metric: str = "Return"):
    groups = _group_files(log_paths)
    if len(groups) == 1:
        key = list(groups.keys())[0]
        _plot_single_group(groups[key], save_path, metric, key.capitalize())
    else:
        base_name = save_path.replace(".png", "")
        for key, paths in groups.items():
            current_save_path = f"{base_name}_{key}.png"
            _plot_single_group(paths, current_save_path, metric, key.capitalize())
            
    if os.path.exists('epsilon_decay_15k.csv'):
        _plot_epsilon_curve(save_path="model_logs/epsilon_decay_plot.png")

    print_average_table(log_paths, metric=metric)