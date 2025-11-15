# dqn_raider.py
# ------------------------------
# Imports
# ------------------------------
import time
import random
from collections import namedtuple, deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import gymnasium as gym
from environment import RaiderGame
import matplotlib.pyplot as plt

# ------------------------------
# Device
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Torch is using: {device}")

# ------------------------------
# Model
# ------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, seed, fc1_units=64, fc2_units=64):
        super().__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)
        self.to(device)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# ------------------------------
# (Optional) Replay Buffer (not used in the outer loop, but available)
# ------------------------------
class ReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple(
            "Experience",
            field_names=["state", "action", "reward", "next_state", "done"]
        )
        self.seed = random.seed(seed)

    def add(self, state, action, reward, next_state, done):
        e = self.experience(state, action, reward, next_state, done)
        self.memory.append(e)

    def sample(self):
        experiences = random.sample(self.memory, k=self.batch_size)
        states = torch.from_numpy(np.vstack([e.state for e in experiences])).float().to(device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences])).long().to(device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences])).float().to(device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences]).astype(np.uint8)).float().to(device)
        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        return len(self.memory)

# ------------------------------
# Agent
# ------------------------------
class DQNAgent:
    def __init__(self, state_size, action_size, seed, lr, fc1_units=64, fc2_units=64, buffer_size=32000, batch_size=128):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)

        self.qnetwork_local = QNetwork(state_size, action_size, seed, fc1_units, fc2_units).to(device)
        self.qnetwork_target = QNetwork(state_size, action_size, seed, fc1_units, fc2_units).to(device)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr)

        self.memory = ReplayBuffer(action_size, buffer_size=buffer_size, batch_size=batch_size, seed=seed)
        self.t_step = 0

    def act(self, state, eps=0.0):
        state_tensor = torch.from_numpy(np.array(state)).float().unsqueeze(0).to(device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state_tensor)
        self.qnetwork_local.train()

        if np.random.random() > eps:
            return action_values.argmax(dim=1).item()
        else:
            return np.random.randint(self.action_size)

    def learn(self, experiences, gamma):
        # Here, experiences is a list of tuples (state, action, reward, next_state, done)
        if isinstance(experiences, tuple) and torch.is_tensor(experiences[0]):
            states, actions, rewards, next_states, dones = experiences
        else:
            states, actions, rewards, next_states, dones = zip(*experiences)
            states = torch.from_numpy(np.vstack(states)).float().to(device)
            actions = torch.from_numpy(np.vstack(actions)).long().to(device)
            rewards = torch.from_numpy(np.vstack(rewards)).float().to(device)
            next_states = torch.from_numpy(np.vstack(next_states)).float().to(device)
            dones = torch.from_numpy(np.vstack(dones).astype(np.uint8)).float().to(device)

        # Targets
        Q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))

        # Expected
        Q_expected = self.qnetwork_local(states).gather(1, actions)

        # Loss + step
        loss = F.mse_loss(Q_expected, Q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Soft update
        self.soft_update(self.qnetwork_local, self.qnetwork_target, tau=1e-3)

        # Return loss value for logging
        return loss.item()

    def soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)
    
def create_agent(env: gym.Env, seed: int, lr: float, fc1_units: int = 64, fc2_units: int = 64, buffer_size: int = 32000, batch_size: int = 128) -> DQNAgent:
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n
    print(f"fc1: {fc1_units}, fc2: {fc2_units}")
    return DQNAgent(state_size=input_dim, action_size=output_dim, seed=seed, lr=lr, fc1_units=fc1_units, fc2_units=fc2_units, buffer_size=buffer_size, batch_size=batch_size)

# ------------------------------
# Config
# ------------------------------
@dataclass
class TrainConfig:
    map_path: str = "map_presets/nowalls.csv"
    num_episodes: int = 750
    max_steps_per_episode: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_rate: float = 0.99
    gamma: float = 0.9
    lr: float = 0.0025
    buffer_size: int = 32000
    batch_size: int = 128
    update_frequency: int = 10
    seed: int = 170715

# ------------------------------
# Builders
# ------------------------------
def create_env(map_path: str) -> RaiderGame:
    return RaiderGame(grid_map=map_path, is_using_full_observation=False)

# ------------------------------
# Training / Evaluation / Viz / Save
# ------------------------------
def train(env: gym.Env, agent: DQNAgent, cfg: TrainConfig, map_name: str):
    """Run training and return a simple log of episode indices where we printed."""
    printed = []

    losses = []

    loss = 0
    for episode in range(cfg.num_episodes):
        state = env.reset()
        epsilon = max(cfg.epsilon_end, cfg.epsilon_start * (cfg.epsilon_decay_rate ** episode))

        for _ in range(cfg.max_steps_per_episode):
            action = agent.act(state, epsilon)
            # Unpack env.step like in your original code
            _, next_state, _, (_, reward), _, truncated, terminated, _ = env.step([action], False, False)
            done = terminated or truncated

            agent.memory.add(state, action, reward, next_state, done)

            if len(agent.memory) >= agent.memory.batch_size:
                batch = agent.memory.sample()
                loss = agent.learn(batch, cfg.gamma)
                losses.append(loss)

            state = next_state
            if done:
                break

        if (episode + 1) % cfg.update_frequency == 0:
            print(f"Episode {episode + 1}: Finished training")
            plot_losses(losses, f"{map_name}_training_loss.png")
            save_model(agent, f"{map_name}_raider_dql.pth")
            printed.append(episode + 1)

    return printed, losses

def evaluate(env: gym.Env, agent: DQNAgent, episodes: int = 100) -> float:
    episode_rewards = []

    for _ in range(episodes):
        state = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.act(state, eps=0.0)
            result = env.step([action], False, False)
            _, next_state, _, (_, reward), _, truncated, terminated, _ = result
            done = terminated or truncated
            # original code indexes last raider’s reward
            episode_reward += reward[env.number_of_raiders - 1]
            state = next_state

        episode_rewards.append(episode_reward)

    return float(sum(episode_rewards) / episodes)

def load_agent_for_eval(
    map_path: str,
    checkpoint_path: str,
    seed: int = 170715,
    lr: float = 0.0025,
    fc1_units: int = 64,
    fc2_units: int = 64,
):
    """
    Build env+agent with the right sizes, load checkpoint weights, and return both.
    Assumes the saved checkpoint matches these hidden sizes.
    """
    env = create_env(map_path)
    agent = create_agent(env, seed=seed, lr=lr, fc1_units=fc1_units, fc2_units=fc2_units)

    # Load weights to the local (acting) network, and mirror to target
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    agent.qnetwork_local.load_state_dict(state_dict, strict=False)
    agent.qnetwork_target.load_state_dict(agent.qnetwork_local.state_dict(), strict=False)
    agent.qnetwork_local.eval()
    agent.qnetwork_target.eval()
    return env, agent

def visualize_checkpoint(
    map_path: str,
    checkpoint_path: str,
    frame_delay: float = 0.1,
    seed: int = 170715,
    lr: float = 0.0025,
    fc1_units: int = 64,
    fc2_units: int = 64,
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
        fc1_units=fc1_units,
        fc2_units=fc2_units,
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

def plot_losses(losses, path: str = "loss.png"):
    if not losses:
        print(f"[plot_losses] No losses to plot; skipping save to {path}")
        return
    fig, ax = plt.subplots()
    ax.plot(losses)
    ax.set_xlabel("Batches")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss over Time")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)  # important: free the figure / avoid state bleed
    print(f"[plot_losses] Saved figure to {path}")

def save_model(agent: DQNAgent, path: str = "new_raider_dql.pth"):
    print("Exporting trained model...")
    torch.save(agent.qnetwork_local.state_dict(), path)
    print(f"Model saved to {path}")

# ------------------------------
# Example main
# ------------------------------
def main(map_path: str = "map_presets/nowalls.csv", num_episodes: int = 1000, buffer_size: int = 32000, batch_size: int = 128, fc1: int = 64, fc2: int = 64):
    print(f"buffer_size: {buffer_size}, batch_size: {batch_size}")
    cfg = TrainConfig(map_path=map_path, num_episodes=num_episodes, buffer_size=buffer_size, batch_size=batch_size)
    env = create_env(cfg.map_path)
    agent = create_agent(env, seed=cfg.seed, lr=cfg.lr, buffer_size=buffer_size, batch_size=batch_size, fc1_units=fc1, fc2_units=fc2)

    map_name = map_path.split("/")[-1].replace(".csv", "")
    print(f"map_name: {map_name}")

    _, losses = train(env, agent, cfg, map_name=map_name)
    print(f"Avg loss: {sum(losses)/len(losses)}")
    plot_losses(losses, f"{map_name}_training_loss.png")

    save_model(agent, path=f"{map_name}_raider_dql.pth")
    avg = evaluate(env, agent, episodes=100)
    print(f"Average reward over 100 test episodes: {avg:.2f}")

    visualize_checkpoint(
        map_path=map_path,
        checkpoint_path=f"{map_name}_raider_dql.pth",
        frame_delay=0.12,
        fc1_units=fc1,
        fc2_units=fc2,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--visualize", action="store_true", help="Run a rollout using a saved checkpoint.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint.")
    parser.add_argument("--map", type=str, default="map_presets/nowalls.csv", help="Path to map CSV.")
    parser.add_argument("--num_episodes", type=int, default=1000, help="Number of training episodes.")
    parser.add_argument("--buffer_size", type=int, default=32000, help="Size of the replay buffer")
    parser.add_argument("--batch_size", type=int, default=128, help="Size of the batches")
    parser.add_argument("--ckpt", type=str, default="new_raider_dql.pth", help="Path to .pth checkpoint.")
    parser.add_argument("--delay", type=float, default=0.1, help="Frame delay in seconds.")
    parser.add_argument("--fc1", type=int, default=64)
    parser.add_argument("--fc2", type=int, default=64)
    args = parser.parse_args()

    if args.visualize:
        visualize_checkpoint(
            map_path=args.map,
            checkpoint_path=args.ckpt,
            frame_delay=args.delay,
            fc1_units=args.fc1,
            fc2_units=args.fc2,
        )
    elif args.evaluate:
        env, agent = load_agent_for_eval(
            map_path=args.map,
            checkpoint_path=args.ckpt,
            fc1_units=args.fc1,
            fc2_units=args.fc2,
        )
        avg_reward = evaluate(env, agent, episodes=500)
        print(f"Average reward over 500 evaluation episodes: {avg_reward:.2f}")
    else:
        # fall back to your normal main() if you kept it
        main(args.map, args.num_episodes, args.buffer_size, args.batch_size, args.fc1, args.fc2)