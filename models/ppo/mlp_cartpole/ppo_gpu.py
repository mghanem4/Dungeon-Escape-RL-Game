import numpy as np
import torch
from torch.distributions import Categorical
import imageio
from IPython.display import Image, HTML
import gymnasium as gym

# Force GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


env = gym.make(
    'CartPole-v1',
    render_mode="rgb_array",
)


def init_weights(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.orthogonal_(m.weight)


# -----------------------------
# ACTOR NETWORK (GPU)
# -----------------------------
actor = torch.nn.Sequential(
    torch.nn.Linear(env.observation_space.shape[0], 32),
    torch.nn.ReLU(),
    torch.nn.Linear(32, 32),
    torch.nn.ReLU(),
    torch.nn.Linear(32, env.action_space.n),
    torch.nn.Softmax(dim=-1),
).to(device)

actor(torch.randn(1, env.observation_space.shape[0]).to(device))


# -----------------------------
# CRITIC NETWORK (GPU)
# -----------------------------
critic = torch.nn.Sequential(
    torch.nn.Linear(env.observation_space.shape[0], 32),
    torch.nn.ReLU(),
    torch.nn.Linear(32, 32),
    torch.nn.ReLU(),
    torch.nn.Linear(32, 1),
).to(device)

critic(torch.randn(1, env.observation_space.shape[0]).to(device))


# -----------------------------
# PPO IMPLEMENTATION (GPU)
# -----------------------------
class Agent:
    def __init__(self, training=True):
        self.gamma = 0.995
        self.lam = 0.8
        self.clip = 0.2
        self.w_entropy = 0.0

        self.actor = actor
        self.critic = critic

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)

        self.grad_norm = 0.5
        self.normalize_avt = True
        self.value_clipping = False
        self.actor_clipping = True

        self.training = training
        self.temp_buffer = []
        self.buffer = []
        self.episode_len = []
        self.episode_win = []
        self.n_epoch = 10
        self.batch_size = 64

    def act(self, observation):
        with torch.no_grad():
            obs_t = torch.tensor(observation, dtype=torch.float32).to(device)
            action_probas = self.actor(obs_t)
            distribution = Categorical(action_probas)
            action = distribution.sample()

            if self.training:
                transition = {
                    "observation": obs_t.detach(),
                    "action_probas": action_probas.detach(),
                    "action_log_proba": distribution.log_prob(action).detach(),
                    "action": action.detach(),
                    "critic": self.critic(obs_t).detach(),
                }
                self.temp_buffer.append(transition)

        return action.cpu().numpy()

    def got_reward(self, reward, done):
        last_transition = self.temp_buffer[-1]
        last_transition["reward"] = reward

        if done:
            n_steps = len(self.temp_buffer)
            lastgaelam = 0

            for t in reversed(range(n_steps)):
                if t == n_steps - 1:
                    nextvalues = last_transition["critic"]
                else:
                    nextvalues = self.temp_buffer[t + 1]["critic"]

                transition = self.temp_buffer[t]
                delta = transition["reward"] - transition["critic"] + self.gamma * float(nextvalues)
                transition["gae_avt"] = lastgaelam = delta + self.gamma * self.lam * lastgaelam
                transition["td_lam"] = transition["gae_avt"] + transition["critic"]

            for t in self.temp_buffer:
                self.buffer.append(t)

            self.episode_len.append(len(self.temp_buffer))
            self.temp_buffer = []

    def optimize_policy(self, optim_step=None):
        if len(self.temp_buffer) > 0:
            self.temp_buffer = []

        if len(self.buffer) == 0:
            return

        avantages = torch.tensor([t["gae_avt"] for t in self.buffer], dtype=torch.float32).to(device)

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
        print(
            f"Step {optim_step if optim_step is not None else 0:>3} : "
            f"c_loss {cumulative_critic_loss:>7.1f}, a_loss {cumulative_actor_loss:>6.2f}, "
            f"m_t_rwd {mean_total_reward:>5.0f}, kl {cumulative_kl:>5.3f}, "
            f"e {cumulative_entropy:>4.2f}, len {men_ep_len:>5.0f}"
        )

        self.buffer = []
        self.episode_len = []
        self.episode_win = []

        return men_ep_len


# -----------------------------
# TRAIN LOOP (GPU)
# -----------------------------
agent = Agent()

n_ep = 100
for optim_step in range(100):
    for ep in range(n_ep):
        observation, _ = env.reset()
        done = False
        step = 0

        while not done:
            action = agent.act(observation)
            observation, reward, done, truncated, info = env.step(action)

            if not done and step > 2000:
                done = True

            agent.got_reward(reward, done)
            step += 1

    men_ep_len = agent.optimize_policy(optim_step)
    if men_ep_len >= 2000:
        break

    n_ep = int(1000 / men_ep_len) + 1

print("Finished")


# -----------------------------
# RENDER EPISODE
# -----------------------------
def show_episode(agent, n_episode=1):
    max_episode_len = 2000
    list_reward = []
    frames = []

    for _ in range(n_episode):
        obs, _ = env.reset()
        done = False
        steps = 0

        while not done:
            action = agent.act(obs)
            obs, reward, done, truncated, info = env.step(action)
            frames.append(env.render())

            if steps >= max_episode_len:
                done = True

            steps += 1

        list_reward.append(reward)

    print(list_reward)
    imageio.mimsave("animation.gif", frames, duration=len(frames) / 1000, loop=0)
    return Image("animation.gif")


show_episode(agent)
