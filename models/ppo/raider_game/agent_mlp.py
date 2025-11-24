import time
import numpy as np
import pandas as pd
from rich import inspect
import torch
from torch.distributions import Categorical
import imageio
from IPython.display import Image, HTML
import gymnasium as gym
from loguru import logger
from environment import RaiderGame


# Force GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def init_weights(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.orthogonal_(m.weight)


# -----------------------------
# PPO IMPLEMENTATION (GPU)
# -----------------------------
class Agent:
    def __init__(self, name, map, override=False):
        self.gamma = 0.999
        self.lam = 0.8
        self.clip = 0.2
        self.w_entropy = 0.2

        self.env = RaiderGame(f"map_presets/{map}.csv")
        self.map_name = map

        # -----------------------------
        # ACTOR NETWORK (GPU)
        # -----------------------------
        self.actor = torch.nn.Sequential(
            torch.nn.Linear(self.env.observation_space.shape[0], 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, self.env.action_space.n),
            torch.nn.Softmax(dim=-1),
        ).to(device)

        self.actor(torch.randn(1, self.env.observation_space.shape[0]).to(device))

        # -----------------------------
        # CRITIC NETWORK (GPU)
        # -----------------------------
        self.critic = torch.nn.Sequential(
            torch.nn.Linear(self.env.observation_space.shape[0], 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        ).to(device)

        self.critic(torch.randn(1, self.env.observation_space.shape[0]).to(device))

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)

        self.grad_norm = 0.5
        self.normalize_avt = True
        self.value_clipping = False
        self.actor_clipping = True

        self.temp_buffer = []
        self.buffer = []
        self.episode_len = []
        self.episode_win = []
        self.n_epoch = 4
        self.batch_size = 64

        self.name = name
        self.print_every = 10  # episodes
        self.last_printed = self.print_every # steps
        self.plot_every = 10 # episodes

        path = f"checkpoints/ppo/{name}"
        # If a checkpoint with this name exists, rename it with an incrementing number
        self.name = name
        import os
        if os.path.exists(path):
            logger.warning(f"Checkpoint with name {name} already exists. {'Overriding it.' if override else 'Changing name.'}")
            if not override:
              i = 1
              while os.path.exists(f"checkpoints/ppo/{name}_{i}"):
                  i += 1
              new_path = f"checkpoints/ppo/{name}_{i}"
              os.rename(path, new_path)
              logger.warning(f"Renamed existing checkpoint to {name}_{i}")
              self.name = f"{name}_{i}"
        os.makedirs(path, exist_ok=True)

        # Steps tracking
        self.step_history = []
        # Loss tracking
        self.loss_history = []               # total loss per optimizer step
        self.loss_components = {             # optional: track components
            "policy": [],
            "value": [],
            "entropy": [],
            "kl": [],
        }


        logger.info(f"Initiated Agent {self.name} with map {map}")

    def act(self, observation, training=True):
        with torch.no_grad():
            obs_t = torch.tensor(observation, dtype=torch.float32).to(device)
            action_probas = self.actor(obs_t)
            distribution = Categorical(action_probas)
            if training:
                action = distribution.sample()
            else:
                action = torch.argmax(action_probas)

            if training:
                transition = {
                    "observation": obs_t.detach(),
                    "action_probas": action_probas.detach(),
                    "action_log_proba": distribution.log_prob(action).detach(),
                    "action": action.detach(),
                    "critic": self.critic(obs_t).detach(),
                }
                self.temp_buffer.append(transition)

        return action.cpu().numpy()

    def got_reward(self, reward, done, truncated, last_obs):
        last_transition = self.temp_buffer[-1]
        last_transition["reward"] = reward

        if done:
            n_steps = len(self.temp_buffer)

            # bootstrap for time-limit, zero for true terminal
            if truncated:
                with torch.no_grad():
                    next_value = self.critic(
                        torch.tensor(last_obs, dtype=torch.float32, device=device)
                    ).item()
            else:
                next_value = 0.0

            lastgaelam = 0.0

            for t in reversed(range(n_steps)):
                transition = self.temp_buffer[t]
                value = transition["critic"].item()
                r = transition["reward"]

                delta = r + self.gamma * next_value - value
                lastgaelam = delta + self.gamma * self.lam * lastgaelam

                gae = torch.tensor(lastgaelam, dtype=torch.float32, device=device)
                transition["gae_avt"] = gae
                transition["td_lam"] = gae + transition["critic"]

                next_value = value

            self.buffer.extend(self.temp_buffer)
            self.episode_len.append(len(self.temp_buffer))
            self.temp_buffer = []


    def optimize_policy(self, optim_step=None):
        if len(self.temp_buffer) > 0:
            self.temp_buffer = []

        if len(self.buffer) == 0:
            return

        avantages = torch.tensor([t["gae_avt"] for t in self.buffer], dtype=torch.float32).to(device)

        logger.warning(f"Buffer Size {len(self.buffer)}, Temp Buffer Size {len(self.temp_buffer)}")

        if self.normalize_avt:
            avantages = (avantages - avantages.mean()) / (avantages.std() + 1e-8)

        for trans, adv in zip(self.buffer, avantages):
            trans["avantage"] = adv

        for ep in range(self.n_epoch):
            cumulative_entropy = 0
            cumulative_kl = 0
            cumulative_critic_loss = 0
            cumulative_actor_loss = 0

            perm = np.random.permutation(np.arange(len(self.buffer)))
            n_batch = len(self.buffer) // self.batch_size

            for i in range(n_batch):
                ids = perm[self.batch_size * i : self.batch_size * (i + 1)]

                obs = torch.stack([self.buffer[k]["observation"] for k in ids]).to(device)
                critic_target = torch.stack([self.buffer[k]["td_lam"] for k in ids]).to(device)
                old_critic = torch.stack([self.buffer[k]["critic"] for k in ids]).to(device)
                old_logp = torch.stack([self.buffer[k]["action_log_proba"] for k in ids]).to(device)
                action = torch.stack([self.buffer[k]["action"] for k in ids]).to(device)
                advantages = torch.stack([self.buffer[k]["avantage"] for k in ids]).to(device)

                # ---- ACTOR UPDATE ----
                new_action_probas = self.actor(obs)
                new_dist = Categorical(new_action_probas)
                new_logp = new_dist.log_prob(action)
                ratios = torch.exp(new_logp - old_logp)

                entropy = new_dist.entropy().mean()

                surr1 = ratios * advantages
                if self.actor_clipping:
                    surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * advantages
                    actor_loss = -torch.min(surr1, surr2).mean() - self.w_entropy * entropy
                else:
                    actor_loss = -surr1.mean() - self.w_entropy * entropy

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                if self.grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_norm)
                self.actor_optimizer.step()

                # ---- CRITIC UPDATE ----
                values = self.critic(obs)
                if self.value_clipping:
                    sq = (values - critic_target).pow(2)
                    sq_clip = (torch.clamp(values, old_critic - self.clip, old_critic + self.clip) - critic_target).pow(2)
                    critic_loss = torch.max(sq, sq_clip).mean()
                else:
                    critic_loss = torch.nn.functional.mse_loss(values, critic_target)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()

                kl = ((ratios - 1) - torch.log(ratios)).mean()

                cumulative_entropy += entropy.item()
                cumulative_kl += kl.item()
                cumulative_actor_loss += actor_loss.item()
                cumulative_critic_loss += critic_loss.item()

            cumulative_entropy /= n_batch
            cumulative_kl /= n_batch
            cumulative_actor_loss /= n_batch
            cumulative_critic_loss /= n_batch

        mean_total_reward = sum([t["reward"] for t in self.buffer]) / len(self.episode_len)
        men_ep_len = sum(self.episode_len) / len(self.episode_len)

        # Update loss history
        self.loss_history.append(cumulative_actor_loss + cumulative_critic_loss)
        self.loss_components["policy"].append(cumulative_actor_loss)
        self.loss_components["value"].append(cumulative_critic_loss)
        self.loss_components["entropy"].append(cumulative_entropy)
        self.loss_components["kl"].append(cumulative_kl)

        logger.info(
            f"Step {optim_step if optim_step is not None else 0:>3} : "
            f"c_loss {cumulative_critic_loss:>7.1f}, a_loss {cumulative_actor_loss:>6.2f}, "
            f"m_t_rwd {mean_total_reward:>5.0f}, kl {cumulative_kl:>5.3f}, "
            f"e {cumulative_entropy:>4.2f}, len {men_ep_len:>5.0f}"
        )

        self.buffer = []
        self.episode_len = []
        self.episode_win = []
        # Decay entropy
        self.w_entropy *= 0.99

        return men_ep_len
    
    def train(self, num_episodes=100):
        reward_history = []
        avg_reward = []
        # noexit is a survival map, so we need more target steps, other maps are escape so less steps is encouraged
        target_steps = (500 if self.map_name == "noexit" else 125) * 8


        for optim_step in range(400):
            for ep in range(num_episodes):
                ep_rewards = 0
                observation = self.env.reset()
                done = False
                step = 0

                while not done:
                    action = self.act(observation)
                    _, observation, _, (_, reward), _, truncated, terminated, _ = self.env.step([action])
                    reward = reward[0]
                    ep_rewards += reward
                    done = terminated or truncated

                    self.got_reward(reward, done, truncated, observation)
                    step += 1
                
                reward_history.append(ep_rewards)
                avg_reward.append(sum(reward_history[-10:]) / 10.0)
                if ep % self.plot_every == 0:
                    plot_rewards(reward_history, avg_reward, name=self.name, filename=f"checkpoints/ppo/{self.name}/rewards.png")

                if ep % self.print_every == 0:
                    logger.info(f"Training progress: {ep}/{num_episodes} episodes completed")

            men_ep_len = self.optimize_policy(optim_step)
            self.step_history.append(men_ep_len)
            logger.info(f"Completed optimization step {optim_step}, mean episode length: {men_ep_len}")
            mean_reward_step = sum(reward_history) / len(reward_history)
            # Plot Update step
            plot_loss(self.loss_history, self.loss_components, name=self.name, filename=f"checkpoints/ppo/{self.name}/loss.png")
            plot_steps(self.step_history, name=self.name, filename=f"checkpoints/ppo/{self.name}/steps.png")
            logger.info("avg reward", )

            if self.map_name == "nomonster":
                if avg_reward < 10:
                    logger.info("Mean episode length below threshold for nomonster, stopping training.")
                    break
            elif self.map_name == "noexit":
                if men_ep_len > 450:
                    logger.info("Mean episode length above threshold for noexit, stopping training.")
                    break
            else:
                if mean_reward_step > 15:
                    logger.info("Mean episode length below threshold, stopping training.")
                    break

            self.save_checkpoint()
            # Determine number of episodes for next training epoch
            num_episodes = int(target_steps / men_ep_len) + 1

        logger.info("Finished Training")


    def evaluate(self, episodes):
        """
        Evaluate the agent over a number of episodes.

        Args:
            episodes (int): Number of episodes to evaluate.

        Returns:
            avg_reward (float): Average reward over the evaluation episodes.
        """
        total_reward = 0.0
        logger.info("Commencing Evaluation")
        for ep in range(episodes):
            if (ep + 1) % 100 == 0:
                logger.info(f"Evaluation progress: {ep + 1}/{episodes} episodes completed")

            state = self.env.reset()
            done = False
            ep_reward = 0.0
            while not done:
                action = self.act(state, training=False)
                _, next_state, _, (_, reward), _, truncated, terminated, _ = self.env.step([action])
                reward = reward[0]
                done = terminated or truncated
                state = next_state
                ep_reward += reward
            total_reward += ep_reward
        avg_reward = total_reward / episodes
        return avg_reward

    def save_checkpoint(self):
        path = f"checkpoints/ppo/{self.name}/checkpoint.pth"
        torch.save(self.actor.state_dict(), path)
        logger.info(f"Checkpoint saved to {path}")

        # Write a README with basic info
        readme_path = f"checkpoints/ppo/{self.name}/README.txt"
        with open(readme_path, "w") as f:
            f.write(f"Agent Name: {self.name}\n")
            f.write(f"Environment Map: {self.map_name}\n")
        logger.info(f"README saved to {readme_path}")


    def load_checkpoint(self):
        checkpoint_path = f"checkpoints/ppo/{self.name}/checkpoint.pth"
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.actor.load_state_dict(state_dict)
        self.actor.eval()  # set the network to evaluation mode
        logger.info(f"Checkpoint loaded.")

    def visualize(self):
        """
        Run a rollout using the current policy and visualize it.
        """
        state = self.env.reset()
        done = False
        total_reward = 0.0
        while not done:
            action = self.act(state)
            grid, next_state, _, (_, reward), _, truncated, terminated, _ = self.env.step([action], False, False)
            reward = reward[0]
            done = terminated or truncated
            state = next_state
            self.env.render(grid)
            time.sleep(0.1)
            total_reward += reward
        logger.info(f"Rollout completed. Total Reward: {total_reward}")
        self.env.close()

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 4))
def plot_rewards(reward_history, avg_reward, name, filename):
    plt.clf()
    df = pd.DataFrame(
        {"x": range(len(reward_history)), "Reward": reward_history, "Average": avg_reward}
    )
    plt.plot(df["x"], df["Reward"], linewidth=0.8, alpha=0.9, label="Reward")
    plt.fill_between(df["x"], df["Reward"], df["Average"], color="skyblue", alpha=0.4)
    plt.title(f"Rewards - {name}", fontsize=14)
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.savefig(filename)
    plt.close()

def plot_steps(steps, name, filename):
    plt.clf()
    df = pd.DataFrame(
        {"x": range(len(steps)), "Step": steps}
    )
    plt.plot(df["x"], df["Step"], linewidth=0.8, alpha=0.9, label="Step")
    plt.fill_between(df["x"], df["Step"], color="red", alpha=0.4)
    plt.title(f"Avg Steps over k episodes - {name}", fontsize=14)
    plt.xlabel("Update Step", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.savefig(filename)
    plt.close()

def plot_loss(loss_history, components, name, filename):
    plt.clf()
    plt.plot(loss_history, label="total_loss", color="red", linewidth=1)
    if components:
        if "policy" in components:
            plt.plot(components["policy"], label="policy")
        if "value" in components:
            plt.plot(components["value"], label="value")
        if "entropy" in components:
            plt.plot(components["entropy"], label="entropy")
    plt.legend()
    plt.title(f"Training Loss - {name}")
    plt.xlabel("Update Step")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()