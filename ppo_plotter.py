# plot_losses.py
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# Config
# ==============================

# Base directory containing subdirs like checkpoints/ppo/[dir_name]/plots/loss_data.csv
BASE_DIR = "checkpoints/ppo"

# Output image file
OUTPUT_PNG = "plots/ppo/entropy_sweep.png"
# OUTPUT_PNG = "plots/ppo/gae_sweep.png"
# OUTPUT_PNG = "plots/ppo/learning_rate_sweep.png"
# OUTPUT_PNG = "plots/ppo/nsteps_sweep.png"

# Optional rolling window for smoothing (set to 1 to disable)
SMOOTH_WINDOW = 40  # e.g. 20 for smoothing
USE_ITERATION_X = False  # True => x-axis = update index (0..N-1), False => timesteps


# Map directory name -> legend label
# If a dir_name is not here, it will just use the dir_name as label.
LABEL_MAP = {
    "grid_with_weapon": "entropy_coef = 0.02 (default)",
    "exp_ent_0.0": "entropy_coef = 0.0",
    "exp_ent_0.01": "entropy_coef = 0.01",
    "exp_ent_0.03": "entropy_coef = 0.03",
    # "grid_with_weapon": "gae_lambda = 0.95 (default)",
    # "exp_gae_0.90": "gae_lambda = 0.90",
    # "exp_gae_0.97": "gae_lambda = 0.97",
    # "exp_gae_0.99": "gae_lambda = 0.99",
    # "grid_with_weapon": "lr = 1e-4 (default)",
    # "exp_lr_5e-5": "lr = 5e-5",
    # "exp_lr_3e-4": "lr = 3e-4",
    # "exp_lr_5e-4": "lr = 5e-4",
    # "grid_with_weapon": "nsteps = 4096 (default)",
    # "exp_nsteps_512": "nsteps = 512",
    # "exp_nsteps_1024": "nsteps = 1024",
    # "exp_nsteps_2048": "nsteps = 2048",
}


def find_loss_csvs(base_dir: str):
    """
    Yield (dir_name, csv_path) for each subdir that has plots/loss_data.csv
    under checkpoints/ppo/[dir_name]/plots/loss_data.csv
    """
    for dir_name in sorted(os.listdir(base_dir)):
        full_dir = os.path.join(base_dir, dir_name)
        if not os.path.isdir(full_dir):
            continue
        csv_path = os.path.join(full_dir, "plots", "loss_data.csv")
        if os.path.isfile(csv_path):
            yield dir_name, csv_path


def load_and_plot():
    plt.figure(figsize=(10, 6))

    any_curve = False

    for dir_name, csv_path in find_loss_csvs(BASE_DIR):
        # Optional: only plot runs explicitly in LABEL_MAP
        if LABEL_MAP and dir_name not in LABEL_MAP:
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[WARN] Failed to read {csv_path}: {e}")
            continue

        if "timesteps" not in df.columns or "loss" not in df.columns:
            print(f"[WARN] {csv_path} missing required columns 'timesteps' and/or 'loss'")
            continue

        # sort and reset index so index == "iteration"
        df = df.sort_values("timesteps").reset_index(drop=True)

        # x-axis: either iteration index or timesteps
        if USE_ITERATION_X:
            x = df.index  # 0..N-1 (PPO updates)
            x_label = "Update iteration"
        else:
            x = df["timesteps"]
            x_label = "Timesteps"

        # smoothing
        if SMOOTH_WINDOW > 1:
            df["loss_smooth"] = df["loss"].rolling(SMOOTH_WINDOW, min_periods=1).mean()
            y = df["loss_smooth"]
        else:
            y = df["loss"]

        label = LABEL_MAP.get(dir_name, dir_name)

        plt.plot(x, y, label=label)
        any_curve = True
        print(f"[INFO] Plotted {dir_name} from {csv_path}")

    if not any_curve:
        print("[ERROR] No valid loss_data.csv files found. Nothing to plot.")
        return

    plt.xlabel(x_label)
    plt.ylabel("Loss")
    plt.title("PPO Training Loss (multiple runs)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(OUTPUT_PNG)
    print(f"[INFO] Saved plot to {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    load_and_plot()
