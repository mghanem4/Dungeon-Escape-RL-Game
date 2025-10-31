"""
This is an old implementation. Results are fluctuating, so I'm keeping it for reference.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
from loguru import logger

# ----- 1) Thin adapter to make RaiderGame look like a standard Gym env -----
class RaiderSingleAgentWrapper:
    def __init__(self, env):
        self.env = env
        self.observation_space = env.update_observation(env.raider_positions).shape  # tuple-like
        self.action_space_n = 8

    def reset(self):
        obs = self.env.reset(random_start=True)
        return obs.astype(np.float32)

    def step(self, action):
        # RaiderGame.step expects: raider_actions list, is_paused, is_monster_paused
        grid, obs, monsterside_vision, (monster_r, raider_r), (monster_pos, raider_pos), truncated, terminated, info = \
            self.env.step([int(action)], is_paused=False, is_monster_paused=False)

        # reward is first raider's reward, or 0 if empty
        reward = raider_r[0] if len(raider_r) > 0 else 0.0
        done = bool(truncated or terminated)
        return obs.astype(np.float32), float(reward), done, info

# ----- 2) Actor Critic nets -----
class ActorNet(nn.Module):
    def __init__(self, obs_dim, n_actions, h1=40, h2=35, h3=30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h1), nn.Tanh(),
            nn.Linear(h1, h2), nn.Tanh(),
            nn.Linear(h2, h3), nn.Tanh(),
            nn.Linear(h3, n_actions)
        )

    def forward(self, x):
        return self.net(x)  # logits

class CriticNet(nn.Module):
    def __init__(self, obs_dim, h=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h), nn.Tanh(),
            nn.Linear(h, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# ----- 3) PPO agent -----
class PPOAgent:
    def __init__(
        self,
        obs_dim,
        n_actions=8,
        gamma=0.98,
        lam=1.0,
        clip_eps=0.2,
        policy_lr=1e-2,
        value_lr=1e-3,
        value_coef=0.5,
        entropy_coef=0.01,
        device="cpu"
    ):
        self.logger = logger
        self.logger.info("Initializing PPO Agent on device: {}", device)
        self.device = torch.device(device)
        self.actor = ActorNet(obs_dim, n_actions).to(self.device)
        self.critic = CriticNet(obs_dim).to(self.device)

        self.opt_pi = optim.Adam(self.actor.parameters(), lr=policy_lr)
        self.opt_v  = optim.Adam(self.critic.parameters(), lr=value_lr)

        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.n_actions = n_actions

    @torch.no_grad()
    def act(self, obs_np):
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.actor(obs)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        action = dist.sample()
        logp = dist.log_prob(action)
        value = self.critic(obs)
        return int(action.item()), float(logp.item()), float(value.item())

    def evaluate_actions(self, obs_t, act_t):
        logits = self.actor(obs_t)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        logp = dist.log_prob(act_t)
        entropy = dist.entropy()
        value = self.critic(obs_t)
        return logp, entropy, value

    def ppo_update(self, batch, epochs=4, minibatch_size=256):
        obs = torch.tensor(np.array(batch.obs), dtype=torch.float32, device=self.device)
        acts = torch.tensor(np.array(batch.acts), dtype=torch.int64, device=self.device)
        old_logp = torch.tensor(np.array(batch.logp), dtype=torch.float32, device=self.device)
        ret = torch.tensor(np.array(batch.returns), dtype=torch.float32, device=self.device)
        adv = torch.tensor(np.array(batch.adv), dtype=torch.float32, device=self.device)

        # normalize advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        N = obs.size(0)
        idxs = np.arange(N)

        for _ in range(epochs):
            np.random.shuffle(idxs)
            for start in range(0, N, minibatch_size):
                mb = idxs[start:start + minibatch_size]
                mb_obs = obs[mb]
                mb_acts = acts[mb]
                mb_old_logp = old_logp[mb]
                mb_ret = ret[mb]
                mb_adv = adv[mb]

                new_logp, entropy, value = self.evaluate_actions(mb_obs, mb_acts)

                ratio = torch.exp(new_logp - mb_old_logp)
                unclipped = ratio * mb_adv
                clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(unclipped, clipped).mean()

                value_loss = nn.functional.mse_loss(value, mb_ret)

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()

                self.opt_pi.zero_grad()
                self.opt_v.zero_grad()
                loss.backward()
                self.opt_pi.step()
                self.opt_v.step()

# ----- 4) Rollout buffer with GAE -----
Traj = namedtuple("Traj", ["obs", "acts", "logp", "vals", "rews", "dones"])
Batch = namedtuple("Batch", ["obs", "acts", "logp", "returns", "adv"])

def collect_rollout(env, agent, horizon=2048):
    obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
    obs = env.reset()
    for _ in range(horizon):
        a, lp, v = agent.act(obs)
        next_obs, r, done, info = env.step(a)

        obs_buf.append(obs)
        act_buf.append(a)
        logp_buf.append(lp)
        val_buf.append(v)
        rew_buf.append(r)
        done_buf.append(done)

        obs = next_obs
        if done:
            obs = env.reset()

    # bootstrap last value
    with torch.no_grad():
        last_v = agent.critic(
            torch.tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
        ).item()

    # compute GAE
    adv = np.zeros_like(rew_buf, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(len(rew_buf))):
        next_v = last_v if t == len(rew_buf) - 1 else val_buf[t + 1]
        nonterminal = 0.0 if done_buf[t] else 1.0
        delta = rew_buf[t] + agent.gamma * next_v * nonterminal - val_buf[t]
        gae = delta + agent.gamma * agent.lam * nonterminal * gae
        adv[t] = gae
    returns = (np.array(val_buf, dtype=np.float32) + adv).astype(np.float32)

    traj = Traj(obs=np.array(obs_buf), acts=np.array(act_buf), logp=np.array(logp_buf),
                vals=np.array(val_buf), rews=np.array(rew_buf), dones=np.array(done_buf))
    batch = Batch(obs=traj.obs, acts=traj.acts, logp=traj.logp, returns=returns, adv=adv)
    return batch

# ----- 5) Training loop skeleton -----
def train_ppo(raider_env, total_updates=1000, horizon=2048, device="cpu"):
    
    env = RaiderSingleAgentWrapper(raider_env)
    obs_dim = int(np.prod(env.observation_space))
    agent = PPOAgent(
        obs_dim=obs_dim,
        n_actions=env.action_space_n,
        gamma=0.98,
        lam=1.0,
        clip_eps=0.2,
        policy_lr=1e-2,
        value_lr=1e-3,
        device=device
    )

    for update in range(1, total_updates + 1):
        batch = collect_rollout(env, agent, horizon=horizon)
        agent.ppo_update(batch, epochs=10, minibatch_size=512)

        if update % 10 == 0:
            # simple evaluation
            returns = []
            for _ in range(5):
                o = env.reset()
                done = False
                ep_ret = 0.0
                while not done:
                    a, _, _ = agent.act(o)
                    o, r, done, _ = env.step(a)
                    ep_ret += r
                returns.append(ep_ret)
            logger.info(f"Update {update} | AvgReturn {np.mean(returns):.2f}")

    return agent

if __name__ == "__main__":
    from environment import RaiderGame
    env = RaiderGame(grid_map="map_presets/nowalls.csv", max_timesteps=500, random_start=True)
    agent = train_ppo(env, total_updates=300, horizon=2048, device="cuda" if torch.cuda.is_available() else "cpu")