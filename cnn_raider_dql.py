import os
import math
import time
import random
import csv
from collections import deque, namedtuple
from pathlib import Path
from typing import Tuple, List, Optional

import matplotlib.pyplot as plt
import model_logs.plot_log as plotter

import numpy as np
import gymnasium as gym


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from environment import RaiderGame

import os, tempfile

from helpers.time import change_speed, get_timeout
from overlays.overlays import Overlay, OverlayType, cleanup_overlays
from shortcuts.shortcuts import ShortcutListener
from loguru import logger





def _ensure_parent_dir(path: str) -> str:
    path = os.path.normpath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path

def atomic_torch_save(obj, path: str):
    path = _ensure_parent_dir(path)
    dir_ = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=dir_, prefix=".tmp_ckpt_", suffix=".pth")
    os.close(fd)

    try:
        # 1) write to temp
        torch.save(obj, tmp)

        try:
            # 2) try to atomically replace the old checkpoint
            os.replace(tmp, path)
        except PermissionError as e:
            print(f"[atomic_torch_save] WARNING: could not replace '{path}' "
                  f"(file in use). Leaving temp checkpoint at '{tmp}'.\n"
                  f"Error: {e}")
            return

    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


# ----------------------------
# Utilities
# ----------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def save_to_csv(path: str, data: dict):
    _ensure_parent_dir(path)
    file_exists = os.path.isfile(path)
    
    with open(path, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)



# ----------------------------
# Neural Network (Atari DQN-style)
# ----------------------------
class QNetwork(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden_dim: int = 256):
        super().__init__()
        # Works on tiny grids (e.g., 7x31) because all kernels are 3x3 with padding
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),         nn.ReLU(inplace=True),
            # Downsample gently; ceil_mode=True avoids 0-sized outputs on odd sizes
            nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),         nn.ReLU(inplace=True),
        )
        # Heads will be built lazily after we know the flattened dim
        self.fc1 = None
        self.fc2 = None
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim

    def build_head(self, flat_dim: int):
        self.fc1 = nn.Linear(flat_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ----------------------------
# Replay Buffer
# ----------------------------
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


# ----------------------------
# DQN Agent
# ----------------------------
class DQNAgent:
    def __init__(
        self,
        num_actions: int,
        input_shape: Tuple[int, int, int],
        lr: float = 1e-4,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.1,
        eps_decay_steps: int = 250_000,
        target_sync_every: int = 10_000,
        buffer_capacity: int = 100_000,
        hidden_dim: int = 256,
        device: str = None,
    ):
        self.num_actions = num_actions
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.target_sync_every = target_sync_every
        self.learn_step = 0

        self.device = torch.device(device) if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        C = input_shape[2]  # channels (HWC)
        self.online_net = QNetwork(in_channels=C, num_actions=num_actions, hidden_dim=hidden_dim).to(self.device)
        self.target_net = QNetwork(in_channels=C, num_actions=num_actions, hidden_dim=hidden_dim).to(self.device)

        # Build heads by probing a dummy tensor
        with torch.no_grad():
            dummy = torch.zeros(1, C, input_shape[0], input_shape[1], device=self.device)
            x = self.online_net.features(dummy)
            flat_dim = x.view(1, -1).size(1)
            self.online_net.build_head(flat_dim)
            self.target_net.build_head(flat_dim)
            # Copy initial weights
            self.online_net.to(self.device)
            self.target_net.to(self.device)
            self.target_net.load_state_dict(self.online_net.state_dict())

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(buffer_capacity)

    @torch.no_grad()
    def act(self, obs_hwc: np.ndarray, eps: float | None = None) -> int:
        if random.random() < eps:
            return random.randrange(self.num_actions)
        x = torch.from_numpy(obs_hwc).permute(2, 0, 1).unsqueeze(0).to(self.device).float()
        q = self.online_net(x)
        return int(q.argmax(dim=1).item())

    def store(self, s, a, r, s2, done):
        self.replay.push(s, a, r, s2, done)

    def train_step(self, batch_size: int, global_step: int):
        if len(self.replay) < batch_size:
            return None

        transitions = self.replay.sample(batch_size)
        # Convert batch to tensors
        states = torch.from_numpy(np.stack(transitions.state)).permute(0, 3, 1, 2).to(self.device).float()
        next_states = torch.from_numpy(np.stack(transitions.next_state)).permute(0, 3, 1, 2).to(self.device).float()
        actions = torch.tensor(transitions.action, device=self.device, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(transitions.reward, device=self.device, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(transitions.done, device=self.device, dtype=torch.float32).unsqueeze(1)

        # Compute current Q(s,a)
        q_values = self.online_net(states).gather(1, actions)

        with torch.no_grad():
            # Max over next actions from target network
            next_q = self.target_net(next_states).max(1, keepdim=True)[0]
            target = rewards + (1.0 - dones) * self.gamma * next_q

        loss = F.smooth_l1_loss(q_values, target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_step += 1
        if self.learn_step % self.target_sync_every == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def save(self, path: str):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)

        state ={
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            }
        
        atomic_torch_save(state, path)


# ----------------------------
# Environment bootstrap
# ----------------------------
def create_env(map_path: str, reward_struct: str = None) -> RaiderGame:
    # Pass reward_struct if the env supports it, otherwise assumes map-based init
    # We pass it as a kwarg if not None to be safe if RaiderGame supports it
    if reward_struct:
        # Assuming RaiderGame can accept a config path for rewards
        env = RaiderGame(grid_map=map_path, is_using_full_observation=True, reward_struct=reward_struct)
    else:
        env = RaiderGame(grid_map=map_path, is_using_full_observation=True)
    return env

# ----------------------------
# Training loop
# ----------------------------
def train(
    episodes: int = 15000,
    max_steps_per_episode: int = 500,
    batch_size: int = 32,
    buffer_warmup: int = 5_000,
    buffer_capacity: int = 100_000,
    seed: int = 0,
    lr: float = 1e-4,
    gamma: float = 0.99,
    eps_start: float = 1.0,
    eps_end: float = 0.01,
    eps_decay: float = 0.99, # For exponential
    epsilon_function: str = 'linear', # 'linear' or 'exp'
    target_sync: int = 10_000,
    update_frequency: int = 1, # train every X steps
    hidden_dim: int = 256,
    reward_struct: str = None,
    save_path: str = "cnn_checkpoints/cnn_dqn.pth",
    map_path: str = "map_presets/grid.csv",
    csv_path: str = None,
    sweep_type: str | None = None
):
    map_name = map_path.split("/")[-1].replace(".csv", "")
    
    set_seed(seed)
    # Pass reward struct to env creator
    try:
        env = create_env(map_path=map_path, reward_struct=reward_struct)
    except TypeError:
        # Fallback if RaiderGame doesn't accept reward_struct
        print("[train] Warning: RaiderGame did not accept reward_struct. Using default.")
        env = create_env(map_path=map_path)

    num_actions = env.action_space.n

    # use the env’s CNN obs shape
    in_shape = (env.grid_height, env.grid_width, env.channels)

    agent = DQNAgent(
        num_actions=num_actions,
        input_shape=in_shape,
        lr=lr,
        gamma=gamma,
        eps_start=eps_start,
        eps_end=eps_end,
        eps_decay_steps=250_000, # Kept for internal logic if needed, but we drive eps manually below
        target_sync_every=target_sync,
        buffer_capacity=buffer_capacity,
        hidden_dim=hidden_dim,
        device=None,
    )

    # Determine log path
    if csv_path:
        csv_log_path = csv_path
    elif sweep_type:
        csv_log_path = f"cnn_logs/cnn_{map_name}_{sweep_type}_log.csv"
    else:
        csv_log_path = f"cnn_logs/cnn_{map_name}_log.csv"

    global_step = 0
    returns = []
    losses = []

    # Linear decay parameters
    if epsilon_function == 'linear':
        # Epsilon decays from eps_start to eps_end over the first 60% of episodes,
        # then stays at eps_end for the remaining 40%.
        DECAY_FRACTION = 0.6
        decay_episodes = max(1, int(episodes * DECAY_FRACTION))
        decay_episodes = max(decay_episodes, 2)  # avoid division by zero later

    
    print(f"Starting training. Logs: {csv_log_path}, Update Freq: {update_frequency}, Eps Func: {epsilon_function}")

    for ep in range(1, episodes + 1):
        state = env.reset(random_start=True)
        ep_return = 0.0
        ep_losses = []

        # Calculate Epsilon
        if epsilon_function == 'linear':
            if ep <= decay_episodes:
                # Linearly interpolate from eps_start -> eps_end over [1 .. decay_episodes]
                progress = (ep - 1) / (decay_episodes - 1)
                eps_episode = eps_start - progress * (eps_start - eps_end)
            else:
                # After 60% of training, keep epsilon fixed at eps_end
                eps_episode = eps_end
        elif epsilon_function == 'exp':
            # Decay per episode
            eps_episode = max(eps_end, eps_start * (eps_decay ** (ep - 1)))
        else:
            eps_episode = eps_start  # Fallback

        for t in range(max_steps_per_episode):
            action = agent.act(state, eps=eps_episode)

            _, next_state, _, (monster_r, raider_r), _, truncated, terminated, _ = env.step([action], False, False)
            done = bool(truncated or terminated)

            reward = float(raider_r[0] if isinstance(raider_r, (list, tuple, np.ndarray)) else raider_r)

            next_state = next_state.astype(np.float32)

            agent.store(state, action, reward, next_state, done)
            ep_return += reward
            state = next_state

            # Train with update frequency
            if global_step > buffer_warmup and global_step % update_frequency == 0:
                loss = agent.train_step(batch_size, global_step)
                if loss is not None:
                    losses.append(loss)
                    ep_losses.append(loss)

            global_step += 1
            if done:
                if ep % 10 == 0: # Print every 10 eps to reduce clutter
                    print(f"Ep {ep} | Steps {t+1} | Ret {ep_return:.1f} | Eps {eps_episode:.4f}")
                break
        
        avg_loss = np.mean(ep_losses) if ep_losses else 0.0
        
        # Log episode stats to CSV
        log_data = {
            "Sweep_Type": sweep_type if sweep_type else "Default",
            "Episode": ep,
            "Global_Step": global_step,
            "Return": ep_return,
            "Avg_Loss": avg_loss,
            "Epsilon": eps_episode,
            "Steps": t + 1
        }
        save_to_csv(csv_log_path, log_data)

        returns.append(ep_return)
        if ep % 50 == 0:
            ckpt_path = os.path.join("cnn_checkpoints", f"{map_name}_raider.pth")
            agent.save(ckpt_path)
            plot_losses(losses, f"cnn_losses/cnn_{map_name}_loss.png")
    if (sweep_type):
        final_ckpt_path = os.path.join("cnn_checkpoints", f"{map_name}_{sweep_type}_raider.pth")
    else:
        final_ckpt_path = os.path.join("cnn_checkpoints", f"{map_name}_raider.pth")
    agent.save(final_ckpt_path)
    print(f"Training complete. Checkpoint at {final_ckpt_path}")

def plot_losses(losses, path: str):
    _ensure_parent_dir(path)
    fig = plt.figure()
    plt.plot(losses)
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate(
    env: gym.Env,
    agent: DQNAgent,
    episodes: int = 500,
    *,
    greedy_eps: float = 0.0,
    random_start: bool = True,
    max_steps_per_episode: int | None = None,
    map_path: str | None = None,
    sweep_type: str | None = None
) -> float:
    
    csv_log_path = None
    if map_path:
        map_name = map_path.split("/")[-1].replace(".csv", "")
        if sweep_type:
            csv_log_path = f"cnn_logs/cnn_{map_name}_{sweep_type}_eval_log.csv"
        else:
            csv_log_path = f"cnn_logs/cnn_{map_name}_eval_log.csv"
        print(f"Evaluation logs will be saved to {csv_log_path}")

    def _reset_env():
        try:
            obs = env.reset(random_start=random_start)
        except TypeError:
            obs = env.reset()
        if isinstance(obs, tuple) and len(obs) >= 1:
            obs = obs[0]
        return obs

    def _raider_reward(monster_r, raider_r) -> float:
        if isinstance(raider_r, (list, tuple, np.ndarray)):
            idx = getattr(env, "number_of_raiders", 1) - 1
            idx = max(0, min(idx, len(raider_r) - 1))
            return float(raider_r[idx])
        return float(raider_r)

    episode_rewards: list[float] = []

    for ep in range(episodes):
        state = _reset_env()
        state = state.astype(np.float32) if isinstance(state, np.ndarray) else np.asarray(state, dtype=np.float32)
        ep_ret = 0.0
        steps = 0

        while True:
            action = agent.act(state, eps=greedy_eps)
            step_out = env.step([action], False, False)
            _, next_state, _, (monster_r, raider_r), _, truncated, terminated, _ = step_out
            done = bool(truncated or terminated)

            r = _raider_reward(monster_r, raider_r)
            ep_ret += r

            state = next_state.astype(np.float32)
            steps += 1
            if done or (max_steps_per_episode is not None and steps >= max_steps_per_episode):
                break
        
        if csv_log_path:
            log_data = {
                "Sweep_Type": sweep_type if sweep_type else "Default",
                "Episode": ep,
                "Return": ep_ret,
                "Steps": steps
            }
            save_to_csv(csv_log_path, log_data)
        episode_rewards.append(ep_ret)

    return float(np.mean(episode_rewards)) if episode_rewards else 0.0

def load_agent_for_eval(
    map_path: str,
    checkpoint_path: str,
    *,
    seed: int = 170715,
    lr: float = 1e-4,
    hidden_dim: int = 256,
    device: str | None = None,
):
    """
    Build env+CNN agent, load checkpoint weights.
    """
    env = create_env(map_path)
    if hasattr(env, "grid_height") and hasattr(env, "grid_width") and hasattr(env, "channels"):
        in_shape = (env.grid_height, env.grid_width, env.channels)
    else:
        h, w, c = env.observation_space.shape
        in_shape = (h, w, c)

    agent = DQNAgent(
        num_actions=env.action_space.n,
        input_shape=in_shape,
        lr=lr,
        hidden_dim=hidden_dim, # pass hidden dim for loading
        device=device,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "online_state_dict" in ckpt:
        agent.online_net.load_state_dict(ckpt["online_state_dict"], strict=False)
        if "target_state_dict" in ckpt:
            agent.target_net.load_state_dict(ckpt["target_state_dict"], strict=False)
        else:
            agent.target_net.load_state_dict(agent.online_net.state_dict(), strict=False)
    else:
        agent.online_net.load_state_dict(ckpt, strict=False)
        agent.target_net.load_state_dict(agent.online_net.state_dict(), strict=False)

    agent.online_net.eval()
    agent.target_net.eval()
    return env, agent


def visualize_checkpoint(
    map_path: str,
    checkpoint_path: str,
    frame_delay: float = 0.1,
    seed: int = 170715,
    lr: float = 0.0025,
    hidden_dim: int = 256
):
    map_name = map_path.split("/")[-1].replace(".csv", "")
    env, agent = load_agent_for_eval(
        map_path=map_path,
        checkpoint_path=checkpoint_path,
        seed=seed,
        lr=lr,
        hidden_dim=hidden_dim
    )

    state = env.reset()
    done = False
    while not done:
        action = agent.act(state, eps=0.0)
        grid, next_state, _, (_, _reward), _, truncated, terminated, _ = env.step([action], False, False)
        print(_reward)
        done = terminated or truncated
        state = next_state
        env.render(grid)
        time.sleep(frame_delay)
    env.close()


def visualize(ckpt_path:str,map_path:str, seed:int, lr:float, hidden_dim:int):
    """
    Run a rollout using the current policy and visualize it.
    """
    logger.info("\nStarting evaluation run with rendering...")

    overlays: dict[OverlayType, Overlay] = {}

    # Env states
    speed_multiplier = 1.0
    is_paused = False
    is_monster_paused = False
    # create the shortcut listener
    listener = ShortcutListener()

    if not os.path.exists(f"{ckpt_path}"):
        logger.error(f"Model file {ckpt_path} not found.")
        return

    # model = PPO.load(model_path, env=eval_env_human)

    env, agent = load_agent_for_eval(
        map_path=map_path,
        checkpoint_path=ckpt_path,
        seed=seed,
        lr=lr,
        hidden_dim=hidden_dim
    )
    logger.info("Model loaded for evaluation.")

    state = env.reset(random_start=True)
    exit_flag = False
    while not exit_flag:
        overlays = cleanup_overlays(overlays)

        for key in listener.pressed_keys():
            key = str(key).lower()
            if key == '-':
                speed_multiplier = change_speed(speed_multiplier, -0.1)
                overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
            elif key == '=':
                speed_multiplier = change_speed(speed_multiplier, 0.1)
                overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
            elif key == '0':
                speed_multiplier = 1.0
                overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
            elif key in ['p', 'key.space']:
                if is_paused:
                    is_paused = False
                    overlays[OverlayType.PAUSED] = Overlay(OverlayType.PAUSED, "RESUMED")
                else:
                    is_paused = True
                    overlays[OverlayType.PAUSED] = Overlay(OverlayType.PAUSED, "PAUSED", duration_ms=None)
            elif key == 'm':
                if is_monster_paused:
                    is_monster_paused = False
                    overlays[OverlayType.MONSTER_PAUSED] = Overlay(OverlayType.MONSTER_PAUSED, "MONSTERS RESUMED")
                else:
                    is_monster_paused = True
                    overlays[OverlayType.MONSTER_PAUSED] = Overlay(OverlayType.MONSTER_PAUSED, "MONSTERS PAUSED", duration_ms=None)
            elif key in ['q', 'Q', 'key.esc']:
                exit_flag = True

        if not is_paused:
            action = agent.act(state, eps=0.0)
            # The environment's step function can handle monster pausing internally.
            grid, next_state, _, (_, _reward), _, truncated, terminated, _ = env.step([action], is_paused, is_monster_paused)
            state = next_state

            if terminated or truncated:
                # Reset the environment to start a new episode
                state = env.reset(random_start=True)
        
        # Always render the current state, even when paused.
        # The grid is an internal state of the env, so we don't need to pass it.
        env.render(env.grid, overlays=overlays)
        time.sleep(get_timeout(speed_multiplier))

    env.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    
    # Modes
    parser.add_argument("--visualize", action="store_true", help="Run a rollout using a saved checkpoint.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint.")
    parser.add_argument("--plot-sweeps", nargs='+', help="List of CSV logs to compare (Training).")
    parser.add_argument("--plot-eval-sweeps", nargs='+', help="List of CSV logs to compare (Evaluation).")
    
    # Core Config
    parser.add_argument("--map", type=str, default="map_presets/grid.csv", help="Path to map CSV.")
    parser.add_argument("--reward_struct", type=str, default=None, help="Path to reward YAML.")
    parser.add_argument("--seed", type=int, default=170715, help="Random seed.")
    parser.add_argument("--csv_path", type=str, default=None, help="Direct path to save the log CSV.")
    parser.add_argument("--sweep_type", type=str, default=None, help="Name of the sweep/experiment for logging.")
    
    # Training Hyperparameters
    parser.add_argument("--num_episodes", type=int, default=100, help="Number of training episodes.")
    parser.add_argument("--max_steps_per_episode", type=int, default=100, help="Max steps per ep.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    parser.add_argument("--buffer_warmup", type=int, default=5000, help="Buffer warmup steps.")
    parser.add_argument("--buffer_capacity", type=int, default=100000, help="Replay buffer size.")
    
    # Algorithm Hyperparameters
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--target_sync", type=int, default=10000, help="Target network sync frequency (steps).")
    parser.add_argument("--update_frequency", type=int, default=1, help="Train every X steps.")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Size of the FC layer in QNetwork.")
    
    # Epsilon Strategy
    parser.add_argument("--eps_start", type=float, default=1.0, help="Epsilon start.")
    parser.add_argument("--eps_end", type=float, default=0.01, help="Epsilon end.")
    parser.add_argument("--eps_decay", type=float, default=0.99, help="Epsilon decay factor (for exp).")
    parser.add_argument("--epsilon_function", type=str, default="linear", choices=["linear", "exp"], help="Epsilon decay function.")
    
    # Visuals/Eval
    parser.add_argument("--ckpt", type=str, default="new_raider_dql.pth", help="Path to .pth checkpoint.")
    parser.add_argument("--delay", type=float, default=0.1, help="Frame delay in seconds.")

    args = parser.parse_args()

    if args.plot_sweeps:
        plotter.plot_training_curves(args.plot_sweeps, save_path="model_logs/training_comparison_plot.png",metric="Return")
        # If you SPECIFICALLY want a table for LOSS, you can call the function directly:
        print("\n--- LOSS STATISTICS ---")
        plotter.print_average_table(args.plot_sweeps, metric="Avg_Loss")
    elif args.plot_eval_sweeps:
        plotter.plot_evaluation_curves(args.plot_eval_sweeps, save_path="model_logs/evaluation_comparison_plot.png")
    elif args.visualize:
        # visualize_checkpoint(
        #     map_path=args.map,
        #     checkpoint_path=args.ckpt,
        #     frame_delay=args.delay,
        #     seed=args.seed,
        #     lr=args.lr,
        #     hidden_dim=args.hidden_dim
        # )
        visualize(
            ckpt_path=args.ckpt,
            map_path=args.map,
            seed=args.seed,
            lr=args.lr,
            hidden_dim=args.hidden_dim
        )
    # python cnn_raider_dql.py --visualize --ckpt cnn_checkpoints/grid_raider.pth --map map_presets/grid.csv
    elif args.evaluate:
        env, agent = load_agent_for_eval(
            map_path=args.map,
            checkpoint_path=args.ckpt,
            seed=args.seed,
            lr=args.lr,
            hidden_dim=args.hidden_dim
        )
        avg_reward = evaluate(
            env, 
            agent, 
            episodes=500, 
            map_path=args.map,
            sweep_type=args.sweep_type
        )
        print(f"Average reward over 500 evaluation episodes: {avg_reward:.2f}")
    else:
        os.makedirs("cnn_checkpoints", exist_ok=True)
        train(
            episodes=args.num_episodes,
            max_steps_per_episode=args.max_steps_per_episode,
            batch_size=args.batch_size,
            buffer_warmup=args.buffer_warmup,
            buffer_capacity=args.buffer_capacity,
            seed=args.seed,
            lr=args.lr,
            gamma=args.gamma,
            eps_start=args.eps_start,
            eps_end=args.eps_end,
            eps_decay=args.eps_decay,
            epsilon_function=args.epsilon_function,
            target_sync=args.target_sync,
            update_frequency=args.update_frequency,
            hidden_dim=args.hidden_dim,
            reward_struct=args.reward_struct,
            map_path=args.map,
            csv_path=args.csv_path,
            sweep_type=args.sweep_type
        )