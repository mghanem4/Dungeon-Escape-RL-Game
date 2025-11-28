import os
import math
import time
import random
from collections import deque, namedtuple
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


import numpy as np
import gymnasium as gym


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from environment import RaiderGame

import os, tempfile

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
            # Target is locked (e.g., VSCode/OneDrive/AV). 
            # Keep the temp file and don't kill training.
            print(f"[atomic_torch_save] WARNING: could not replace '{path}' "
                  f"(file in use). Leaving temp checkpoint at '{tmp}'.\n"
                  f"Error: {e}")
            # Don't delete tmp; user can rename it manually later.
            return

    except Exception:
        # If *writing the temp file* failed, try to clean it and re-raise.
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


# ----------------------------
# Neural Network (Atari DQN-style)
# ----------------------------
class QNetwork(nn.Module):
    def __init__(self, in_channels: int, num_actions: int):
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

    def build_head(self, flat_dim: int):
        self.fc1 = nn.Linear(flat_dim, 256)
        self.fc2 = nn.Linear(256, self.num_actions)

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
        self.online_net = QNetwork(in_channels=C, num_actions=num_actions).to(self.device)
        self.target_net = QNetwork(in_channels=C, num_actions=num_actions).to(self.device)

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
def create_env(map_path: str) -> RaiderGame:
    # Try classic Gym id
    env = RaiderGame(grid_map=map_path, is_using_full_observation=True)
    return env

def create_agent(
    env: gym.Env,
    seed: int,
    lr: float,
    *,
    gamma: float = 0.99,
    eps_start: float = 1.0,
    eps_end: float = 0.01,
    eps_decay_steps: int | None = None,
    buffer_capacity: int = 100_000,
    device: str | None = None,
) -> DQNAgent:
    """
    Build a CNN DQNAgent from the environment.
    Notes:
      - batch_size is NOT part of the agent ctor in your CNN version; pass it to train_step().
      - If eps_decay_steps is None, agent will use its internal default (e.g., 250_000).
    """
    # Optional: set seeds here if you want per-agent seeding
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Actions
    num_actions = env.action_space.n

    # Input shape (H, W, C) for CNN
    if hasattr(env, "grid_height") and hasattr(env, "grid_width") and hasattr(env, "channels"):
        in_shape = (env.grid_height, env.grid_width, env.channels)
    else:
        # Fallback to Gym Box space (expects (H, W, C))
        try:
            h, w, c = env.observation_space.shape
            in_shape = (h, w, c)
        except Exception as e:
            raise ValueError(f"Cannot infer CNN input shape from env: {e}")

    # Default decay steps if not provided (keeps behavior flexible)
    if eps_decay_steps is None:
        eps_decay_steps = 250_000

    agent = DQNAgent(
        num_actions=num_actions,
        input_shape=in_shape,
        lr=lr,
        gamma=gamma,
        eps_start=eps_start,
        eps_end=eps_end,
        eps_decay_steps=eps_decay_steps,
        target_sync_every=10_000,
        buffer_capacity=buffer_capacity,
        device=device,
    )

    print(f"[create_agent] in_shape={in_shape}, actions={num_actions}, "
          f"eps: {eps_start}→{eps_end} over {eps_decay_steps} steps, buffer={buffer_capacity}")

    return agent

# ----------------------------
# Training loop
# ----------------------------
def train(
    episodes: int = 2000,
    max_steps_per_episode: int = 500,
    batch_size: int = 32,
    buffer_warmup: int = 5_000,
    seed: int = 0,
    eps_func='exp',
    save_path: str = "cnn_checkpoints/cnn_dqn.pth",
    map_path: str = "map_presets/noexit.csv"
):
    map_name = map_path.split("/")[-1].replace(".csv", "")
    
    set_seed(seed)
    env = create_env(map_path=map_path)
    num_actions = env.action_space.n

    # use the env’s CNN obs shape
    in_shape = (env.grid_height, env.grid_width, env.channels)

    agent = DQNAgent(
        num_actions=num_actions,
        lr=1e-4,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.01,
        eps_decay_steps=250_000,
        target_sync_every=10_000,
        buffer_capacity=100_000,
        input_shape=in_shape,
    )

    global_step = 0
    returns = []
    losses = []

    EPS_START = 1.0
    EPS_END   = 0.01

    DECAY_PORTION = 0.6
    DECAY_EPS = max(1, int(episodes * DECAY_PORTION))
    TOTAL_EPS = episodes
    DELTA = (EPS_START - EPS_END) / max(1, DECAY_EPS - 1)

    for ep in range(1, episodes + 1):
        state = env.reset(random_start=True)
        ep_return = 0.0
        if eps_func == 'exp':
            decay = (EPS_END / EPS_START) ** (1.0 / max(episodes - 1, 1))
        #eps_episode = EPS_START - DELTA * (ep - 1)
            #eps_episode = max(EPS_END, eps_episode)
            eps_episode = max(EPS_END, EPS_START * (decay ** ep))
        elif eps_func=='linear':
            frac = min(ep / float(max(episodes - 1, 1)), 1.0)
            eps_episode = EPS_START + frac * (EPS_END - EPS_START)

        for t in range(max_steps_per_episode):
            action = agent.act(state, eps=eps_episode)

            _, next_state, _, (monster_r, raider_r), _, truncated, terminated, _ = env.step([action], False, False)
            done = bool(truncated or terminated)

            reward = float(raider_r[0] if isinstance(raider_r, (list, tuple, np.ndarray)) else raider_r)

            next_state = next_state.astype(np.float32)

            agent.store(state, action, reward, next_state, done)
            ep_return += reward
            state = next_state

            if global_step > buffer_warmup:
                loss = agent.train_step(batch_size, global_step)
                losses.append(loss)

            global_step += 1
            if done:
                print(f"Episode {ep} finished after {t+1} steps | Return: {ep_return:.1f} | Eps(ep): {eps_episode:.4f}")
                break


        returns.append(ep_return)
        if ep % 10 == 0:
            ckpt_path = os.path.join("cnn_checkpoints", f"{map_name}_raider.pth")
            agent.save(ckpt_path)
            plot_losses(losses, f"cnn_losses/cnn_{map_name}_loss.png")
            print(f"Saved checkpoint to {ckpt_path}")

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
    episodes: int = 100,
    *,
    greedy_eps: float = 0.0,
    random_start: bool = True,
    max_steps_per_episode: int | None = None,
) -> float:
    """
    Greedy evaluation for the CNN agent.
    - Uses env.reset(random_start=...) if available.
    - Works with image HWC observations (float32).
    - Extracts the raider's reward from the (monster_r, raider_r) pair.
    """
    def _reset_env():
        # Handle both reset signatures
        try:
            obs = env.reset(random_start=random_start)
        except TypeError:
            obs = env.reset()
        # Some envs return (obs, info)
        if isinstance(obs, tuple) and len(obs) >= 1:
            obs = obs[0]
        return obs

    def _raider_reward(monster_r, raider_r) -> float:
        # raider_r can be a scalar or a list/array (per raider)
        if isinstance(raider_r, (list, tuple, np.ndarray)):
            # match your classic indexing: last raider
            idx = getattr(env, "number_of_raiders", 1) - 1
            idx = max(0, min(idx, len(raider_r) - 1))
            return float(raider_r[idx])
        return float(raider_r)

    episode_rewards: list[float] = []

    for _ in range(episodes):
        state = _reset_env()
        state = state.astype(np.float32) if isinstance(state, np.ndarray) else np.asarray(state, dtype=np.float32)
        ep_ret = 0.0
        steps = 0

        while True:
            action = agent.act(state, eps=greedy_eps)
            # step: grid, obs, monsterside, (mon_r, raid_r), (mon_pos, raid_pos), truncated, terminated, info
            step_out = env.step([action], False, False)

            # Unpack robustly
            _, next_state, _, (monster_r, raider_r), _, truncated, terminated, _ = step_out
            done = bool(truncated or terminated)

            r = _raider_reward(monster_r, raider_r)
            ep_ret += r

            state = next_state.astype(np.float32)

            steps += 1
            if done or (max_steps_per_episode is not None and steps >= max_steps_per_episode):
                break

        episode_rewards.append(ep_ret)

    return float(np.mean(episode_rewards)) if episode_rewards else 0.0

def load_agent_for_eval(
    map_path: str,
    checkpoint_path: str,
    *,
    seed: int = 170715,
    lr: float = 1e-4,
    gamma: float = 0.99,
    eps_start: float = 0.0,   # for eval you’ll act with eps=0 anyway
    eps_end: float = 0.0,
    eps_decay_steps: int = 1,
    buffer_capacity: int = 100_000,
    device: str | None = None,
):
    """
    Build env+CNN agent, load checkpoint weights (supports both dict and raw state_dict), and return (env, agent).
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
        gamma=gamma,
        eps_start=eps_start,
        eps_end=eps_end,
        eps_decay_steps=eps_decay_steps,
        buffer_capacity=buffer_capacity,
        device=device,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "online_state_dict" in ckpt:
        # CNN-style saved via agent.save(...)
        agent.online_net.load_state_dict(ckpt["online_state_dict"], strict=False)
        if "target_state_dict" in ckpt:
            agent.target_net.load_state_dict(ckpt["target_state_dict"], strict=False)
        else:
            agent.target_net.load_state_dict(agent.online_net.state_dict(), strict=False)
    else:
        # Plain state_dict (older/classic format)
        agent.online_net.load_state_dict(ckpt, strict=False)
        agent.target_net.load_state_dict(agent.online_net.state_dict(), strict=False)

    # 3) Eval mode
    agent.online_net.eval()
    agent.target_net.eval()

    print(f"[load_agent_for_eval] Loaded weights from {checkpoint_path}. "
          f"in_shape={in_shape}, actions={env.action_space.n}, device={agent.device}")

    return env, agent


def visualize_checkpoint(
    map_path: str,
    checkpoint_path: str,
    frame_delay: float = 0.1,
    seed: int = 170715,
    lr: float = 0.0025,
):
    """
    Fully independent visualization:
    - creates env
    - rebuilds agent
    - loads checkpoint
    - runs a single rollout
    """
    map_name = map_path.split("/")[-1].replace(".csv", "")
    env, agent = load_agent_for_eval(
        map_path=map_path,
        checkpoint_path=checkpoint_path,
        seed=seed,
        lr=lr,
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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--visualize", action="store_true", help="Run a rollout using a saved checkpoint.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint.")
    parser.add_argument("--map", type=str, default="map_presets/noexit.csv", help="Path to map CSV.")
    parser.add_argument("--num_episodes", type=int, default=1000, help="Number of training episodes.")
    parser.add_argument("--ckpt", type=str, default="new_raider_dql.pth", help="Path to .pth checkpoint.")
    parser.add_argument("--delay", type=float, default=0.1, help="Frame delay in seconds.")

    args = parser.parse_args()

    if args.visualize:
        visualize_checkpoint(
            map_path=args.map,
            checkpoint_path=args.ckpt,
            frame_delay=args.delay,
        )
    elif args.evaluate:
        env, agent = load_agent_for_eval(
            map_path=args.map,
            checkpoint_path=args.ckpt
        )
        avg_reward = evaluate(env, agent, episodes=500)
        print(f"Average reward over 500 evaluation episodes: {avg_reward:.2f}")
    else:
        os.makedirs("cnn_checkpoints", exist_ok=True)
        train(episodes=args.num_episodes, map_path=args.map)    
