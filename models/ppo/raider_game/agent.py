import torch
import gymnasium as gym
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from environment import RaiderGame

from .config import AgentConfig
from .network import MlpPolicy

# single source of truth for device placement
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(x, dtype=torch.float32):
    # handles lists, numpy arrays, scalars, and tensors
    return torch.as_tensor(x, dtype=dtype, device=device)


# Map environment observations to the input size expected by the network (4)
def to_model_state(x):
    t = to_tensor(x).view(-1)
    return t[:4]  # keep first 4 features


def to_model_batch(xs):
    return torch.stack([to_model_state(x) for x in xs], dim=0)


class Agent(AgentConfig):
    def __init__(self):
        self.env = RaiderGame('map_presets/nowalls.csv')
        self.action_size = self.env.action_space.n  # 8 for raider game
        logger.info(f"Action space size: {self.action_size}")
        if self.train_deg:
            self.policy_network = MlpPolicy(action_size=self.action_size).to(device)
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.k_epoch, gamma=0.999)
        self.loss = 0
        self.criterion = nn.MSELoss()
        self.memory = {
            "state": [],
            "action": [],
            "reward": [],
            "next_state": [],
            "action_prob": [],
            "terminal": [],
            "advantage": [],
            "td_target": [],  # keep as list to always match states
            "count": 0,
        }

        # Loss tracking
        self.loss_history = []               # total loss per optimizer step
        self.loss_components = {             # optional: track components
            "policy": [],
            "value": [],
            "entropy": [],
        }

    def new_random_game(self):
        self.env.reset()
        action = self.env.action_space.sample()
        _, next_state, _, (_, reward), _, truncated, terminated, _ = self.env.step([action])
        reward = reward[0]
        return next_state, reward, action, terminated

    def train(self):
        episode = 0
        step = 0
        max_steps = 1e6
        reward_history = []
        avg_reward = []
        solved = False
        steps_clipped = False

        # A new episode
        while not solved and not steps_clipped:
            start_step = step
            episode += 1
            episode_length = 0

            # Get initial state
            state = self.env.reset()

            current_state = state
            total_episode_reward = 1

            # A step in an episode
            while not solved and not steps_clipped:
                step += 1
                episode_length += 1

                # choose action
                current_state_t = to_model_state(current_state)
                prob_a = self.policy_network.pi(current_state_t)
                action = torch.distributions.Categorical(prob_a).sample().item()

                # environment step
                _, next_state, _, (_, reward), _, truncated, terminated, _ = self.env.step([action])
                reward = reward[0]
                done = terminated or truncated

                # reward shaping
                if terminated:
                    reward = -1

                # mask = 0 if done else 1
                self.add_memory(
                    current_state,
                    action,
                    reward / 10.0,
                    next_state,
                    0 if done else 1,
                    prob_a[action].item(),
                )

                current_state = next_state
                total_episode_reward += reward

                if done:
                    episode_length = step - start_step
                    reward_history.append(total_episode_reward)
                    avg_reward.append(sum(reward_history[-10:]) / 10.0)

                    self.finish_path(episode_length)

                    if len(reward_history) > 100 and sum(reward_history[-100:-1]) / 100 >= 195:
                        solved = True
                    
                    if step >= max_steps:
                        logger.warning("Max steps reached, stopping training.")
                        steps_clipped = True

                    logger.info(
                        "episode: %.2f, total step: %.2f, last_episode length: %.2f, last_episode_reward: %.2f, loss: %.4f, lr: %.6f"
                        % (
                            episode,
                            step,
                            episode_length,
                            total_episode_reward,
                            float(self.loss),
                            self.scheduler.get_last_lr()[0],
                        )
                    )

                    self.env.reset()
                    break

            if episode % self.update_freq == 0:
                for _ in range(self.k_epoch):
                    self.update_network()

            if episode % self.plot_every == 0:
                plot_graph(reward_history, avg_reward)
                plot_loss(self.loss_history, self.loss_components)

        self.env.close()

    def update_network(self):
        # model inputs shaped to expected dim
        states = to_model_batch(self.memory["state"])             # [N, 4]
        pi = self.policy_network.pi(states)                      # [N, action_dim]

        actions_idx = to_tensor(self.memory["action"], dtype=torch.long)  # [N, 1]
        new_probs_a = torch.gather(pi, 1, actions_idx)           # [N, 1]

        old_probs_a = to_tensor(self.memory["action_prob"]).unsqueeze(1)  # [N, 1]
        # old_probs_a = to_tensor(self.memory["action_prob"]).unsqueeze(1).detach()  # [N, 1]
        # eps = 1e-8
        # ratio = new_probs_a / (old_probs_a + eps)
        ratio = torch.exp(torch.log(new_probs_a) - torch.log(old_probs_a))

        advantages = to_tensor(self.memory["advantage"])         # [N, 1]
        # advantages: detach from graph and normalize
        # advantages = to_tensor(self.memory["advantage"]).detach()         # [N, 1]
        # advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + eps)


        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

        # Compute losses
        policy_loss_comp = (-torch.min(surr1, surr2)).mean()

        pred_v = self.policy_network.v(states)                   # [N, 1]
        td_target = to_tensor(self.memory["td_target"])          # [N, 1]
        v_loss = 0.5 * (pred_v - td_target).pow(2)
        value_loss_comp = v_loss.mean()

        entropy = torch.distributions.Categorical(pi).entropy().unsqueeze(1)
        entropy_comp = entropy.mean()


        self.loss = (policy_loss_comp + self.v_coef * value_loss_comp - self.entropy_coef * entropy_comp)
        # record losses as floats for plotting
        self.loss_history.append(float(self.loss.detach().cpu()))
        self.loss_components["policy"].append(float(policy_loss_comp.detach().cpu()))
        self.loss_components["value"].append(float(value_loss_comp.detach().cpu()))
        self.loss_components["entropy"].append(float(entropy_comp.detach().cpu()))

        self.optimizer.zero_grad()
        self.loss.backward()

        # optional: gradient clipping for stability
        # torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=0.5)

        self.optimizer.step()
        self.scheduler.step()

    def add_memory(self, s, a, r, next_s, mask, prob):
        # ring buffer trim when full
        if self.memory["count"] < self.memory_size:
            self.memory["count"] += 1
        else:
            self._pop_front()  # drop first element across all fields to keep alignment

        self.memory["state"].append(s)
        self.memory["action"].append([a])        # will be converted to Long in update_network
        self.memory["reward"].append([r])
        self.memory["next_state"].append(next_s)
        self.memory["terminal"].append([mask])   # 1 if not done, 0 if done
        self.memory["action_prob"].append(prob)
        # td_target and advantage are appended in finish_path

    def finish_path(self, length):
        # slice recent path lists
        state = self.memory["state"][-length:]
        reward = self.memory["reward"][-length:]
        next_state = self.memory["next_state"][-length:]
        terminal = self.memory["terminal"][-length:]

        # tensors
        s_model = to_model_batch(state)      # [L, 4]
        ns_model = to_model_batch(next_state)  # [L, 4]
        r = to_tensor(reward)                # [L, 1]
        t = to_tensor(terminal)              # [L, 1]

        with torch.no_grad():
            v_next = self.policy_network.v(ns_model)         # [L, 1]
            td_target = r + self.gamma * v_next * t          # [L, 1]
            v_s = self.policy_network.v(s_model)             # [L, 1]
            delta = td_target - v_s                          # [L, 1]

        # advantages
        advantages = []
        adv = to_tensor([0.0])
        for d in reversed(delta):
            adv = self.gamma * self.lmbda * adv + d
            advantages.append(adv.unsqueeze(0))
        advantages.reverse()
        advantages = torch.cat(advantages, dim=0)  # [L, 1]

        # append to global buffers as Python lists to keep alignment
        self.memory["td_target"].extend(td_target.detach().tolist())     # list of [x]
        self.memory["advantage"].extend(advantages.detach().tolist())    # list of [x]

    def _pop_front(self):
        # drop the first element from every aligned field
        self.memory["state"] = self.memory["state"][1:]
        self.memory["action"] = self.memory["action"][1:]
        self.memory["reward"] = self.memory["reward"][1:]
        self.memory["next_state"] = self.memory["next_state"][1:]
        self.memory["terminal"] = self.memory["terminal"][1:]
        self.memory["action_prob"] = self.memory["action_prob"][1:]
        if self.memory["advantage"]:
            self.memory["advantage"] = self.memory["advantage"][1:]
        if self.memory["td_target"]:
            self.memory["td_target"] = self.memory["td_target"][1:]

    def _clear_memory(self):
        self.memory.update(
            {
                "state": [],
                "action": [],
                "reward": [],
                "next_state": [],
                "action_prob": [],
                "terminal": [],
                "advantage": [],
                "td_target": [],
                "count": 0,
            }
        )


import matplotlib.pyplot as plt
plt.figure(figsize=(8, 4))
def plot_graph(reward_history, avg_reward, filename="rewards.png"):
    plt.clf()
    df = pd.DataFrame(
        {"x": range(len(reward_history)), "Reward": reward_history, "Average": avg_reward}
    )
    plt.plot(df["x"], df["Reward"], linewidth=0.8, alpha=0.9, label="Reward")
    plt.title("Dungeon Escape Game", fontsize=14)
    plt.xlabel("episode", fontsize=12)
    plt.ylabel("score", fontsize=12)
    plt.savefig(filename)
    plt.close()

def plot_loss(loss_history, components=None, filename="loss.png"):
    plt.clf()
    plt.plot(loss_history, label="total_loss", linewidth=1)
    if components:
        if "policy" in components:
            plt.plot(components["policy"], label="policy")
        if "value" in components:
            plt.plot(components["value"], label="value")
        if "entropy" in components:
            plt.plot(components["entropy"], label="entropy")
    plt.legend()
    plt.title("Training Loss")
    plt.xlabel("update step")
    plt.ylabel("loss")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()