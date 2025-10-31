import torch
import gymnasium as gym
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd

from config import AgentConfig
from network import MlpPolicy

# single source of truth for device placement
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(x, dtype=torch.float32):
    # handles lists, numpy arrays, scalars, and tensors
    return torch.as_tensor(x, dtype=dtype, device=device)


class Agent(AgentConfig):
    def __init__(self):
        self.env = gym.make('CartPole-v1')
        self.action_size = self.env.action_space.n  # 2 for cartpole
        if self.train_cartpole:
            self.policy_network = MlpPolicy(action_size=self.action_size).to(device)
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.k_epoch,
                                                   gamma=0.999)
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

    def new_random_game(self):
        self.env.reset()
        action = self.env.action_space.sample()
        screen, reward, terminal, info, _ = self.env.step(action)
        return screen, reward, action, terminal

    def train(self):
        episode = 0
        step = 0
        reward_history = []
        avg_reward = []
        solved = False

        # A new episode
        while not solved:
            start_step = step
            episode += 1
            episode_length = 0

            # Get initial state
            state, reward, action, terminal = self.new_random_game()
            current_state = state
            total_episode_reward = 1

            # A step in an episode
            while not solved:
                step += 1
                episode_length += 1

                # choose action on CUDA
                prob_a = self.policy_network.pi(to_tensor(current_state))
                action = torch.distributions.Categorical(prob_a).sample().item()

                # environment step
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                # reward = -1 if done else reward
                if terminated:   # only on failure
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

                    print(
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

        self.env.close()

    def update_network(self):
        # everything converted once to CUDA
        states = to_tensor(self.memory["state"])                 # [N, state_dim]
        pi = self.policy_network.pi(states)                      # [N, action_dim]

        actions_idx = to_tensor(self.memory["action"], dtype=torch.long)  # [N, 1]
        new_probs_a = torch.gather(pi, 1, actions_idx)           # [N, 1]

        old_probs_a = to_tensor(self.memory["action_prob"]).unsqueeze(1)  # [N, 1]
        ratio = torch.exp(torch.log(new_probs_a) - torch.log(old_probs_a))

        advantages = to_tensor(self.memory["advantage"])         # [N, 1]

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

        pred_v = self.policy_network.v(states)                   # [N, 1]
        td_target = to_tensor(self.memory["td_target"])          # [N, 1] always aligned with states
        v_loss = 0.5 * (pred_v - td_target).pow(2)

        entropy = torch.distributions.Categorical(pi).entropy().unsqueeze(1)

        self.loss = (-torch.min(surr1, surr2) + self.v_coef * v_loss - self.entropy_coef * entropy).mean()

        self.optimizer.zero_grad()
        self.loss.backward()
        self.optimizer.step()
        self.scheduler.step()

        # # optional on-policy clear after an update window
        # if self.clear_after_update:
        #     self._clear_memory()

    def add_memory(self, s, a, r, next_s, mask, prob):
        # ring buffer trim when full
        if self.memory["count"] < self.memory_size:
            self.memory["count"] += 1
        else:
            self._pop_front()  # drop first element across all fields to keep alignment

        self.memory["state"].append(s)
        self.memory["action"].append([a])        # will be converted to Long CUDA in update_network
        self.memory["reward"].append([r])
        self.memory["next_state"].append(next_s)
        self.memory["terminal"].append([mask])   # 1 if not done, 0 if done
        self.memory["action_prob"].append(prob)
        # td_target and advantage are appended in finish_path for this segment

    def finish_path(self, length):
        # slice recent path lists
        state = self.memory["state"][-length:]
        reward = self.memory["reward"][-length:]
        next_state = self.memory["next_state"][-length:]
        terminal = self.memory["terminal"][-length:]

        # to CUDA
        s = to_tensor(state)            # [L, state_dim]
        ns = to_tensor(next_state)      # [L, state_dim]
        r = to_tensor(reward)           # [L, 1]
        t = to_tensor(terminal)         # [L, 1]

        with torch.no_grad():
            v_next = self.policy_network.v(ns)         # [L, 1]
            td_target = r + self.gamma * v_next * t    # [L, 1]
            v_s = self.policy_network.v(s)             # [L, 1]
            delta = td_target - v_s                    # [L, 1]

        # advantages on CUDA
        advantages = []
        adv = to_tensor([0.0])
        for d in reversed(delta):
            adv = self.gamma * self.lmbda * adv + d
            advantages.append(adv.unsqueeze(0))
        advantages.reverse()
        advantages = torch.cat(advantages, dim=0)  # [L, 1]

        # append to global buffers as Python lists to keep perfect alignment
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


def plot_graph(reward_history, avg_reward):
    df = pd.DataFrame(
        {"x": range(len(reward_history)), "Reward": reward_history, "Average": avg_reward}
    )
    plt.plot(df["x"], df["Reward"], linewidth=0.8, alpha=0.9, label="Reward")
    plt.title("CartPole", fontsize=14)
    plt.xlabel("episode", fontsize=12)
    plt.ylabel("score", fontsize=12)
    plt.savefig("score.png")
