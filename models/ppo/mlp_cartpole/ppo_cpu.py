import numpy as np
import torch
from torch.distributions import Categorical
import imageio
from IPython.display import Image,HTML
import gymnasium as gym

env = gym.make('CartPole-v1',
               render_mode="rgb_array",
              )


def init_weights(m):
    if isinstance(m, torch.nn.Linear):
        #torch.nn.init.xavier_uniform(m.weight)
        torch.nn.init.orthogonal_(m.weight)
        #m.bias.data.fill_(0.0)

actor = torch.nn.Sequential(torch.nn.Linear(env.observation_space.shape[0],32),
                            torch.nn.ReLU(),
                            torch.nn.Linear(32,32),
                            torch.nn.ReLU(),
                            torch.nn.Linear(32,env.action_space.n),
                            torch.nn.Softmax(dim=-1),
                           )

#actor.apply(init_weights)
actor(torch.randn(1,env.observation_space.shape[0]))
critic = torch.nn.Sequential(torch.nn.Linear(env.observation_space.shape[0],32),
                             torch.nn.ReLU(),
                             torch.nn.Linear(32,32),
                             torch.nn.ReLU(),
                             torch.nn.Linear(32,1),
                            )

#critic.apply(init_weights)
critic(torch.randn(1,env.observation_space.shape[0]))

class CustomPPO:
    def __init__(self, training = True):
        self.gamma = 0.995
        self.lam = 0.8
        self.clip = 0.2
        self.w_entropy = 0.0
        self.actor = actor
        self.critic = critic
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),lr=1e-3)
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

    def act(self,observation):
        with torch.no_grad():
            observation_tensor = torch.from_numpy(observation)
            action_probas = self.actor(observation_tensor)
            distribution = Categorical(action_probas)
            action = distribution.sample()
    
            if self.training:
                # put transition into the buffer
                transition = {}
                transition["observation"] = observation_tensor.detach()
                transition["action_probas"] = action_probas.detach()
                transition["action_log_proba"] = distribution.log_prob(action).detach()
                transition["action"] = action.detach()
                transition["critic"] = self.critic(observation_tensor).detach()

                self.temp_buffer.append(transition)
            
        return action.numpy()
        
    def got_reward(self,reward,done):
        last_transition = self.temp_buffer[-1]
        assert "reward" not in last_transition, f' Reward already in {last_transition}'
        last_transition["reward"] = reward
        
        if done:
            n_steps = len(self.temp_buffer)
            lastgaelam = 0
            cumulative_reward = 0
            for t in reversed(range(n_steps)):
                if t == n_steps - 1:
                    nextvalues = last_transition["critic"]
                else :
                    nextvalues = self.temp_buffer[t+1]["critic"]
                transition = self.temp_buffer[t]
                # backward accumulate
                # by Generalized Advantage Estimation
                delta = transition["reward"] - transition["critic"] + self.gamma * float(nextvalues)
                transition["gae_avt"] = lastgaelam = delta + self.gamma * self.lam * lastgaelam
                transition["td_lam"] = transition["gae_avt"] + transition["critic"]
                #transition["cumulative_reward"] = cumulative_reward = transition["reward"] + self.gamma * cumulative_reward
                    
            # move all temp_buffer to buffer
            for t in self.temp_buffer:
                self.buffer.append(t)

            self.episode_len.append(len(self.temp_buffer))
            self.temp_buffer = []

    def optimize_policy(self,optim_step=None):
        if len(self.temp_buffer) > 0:
            self.temp_buffer = []
        if len(self.buffer) == 0:
            return

        # calculate / normalize avantages / cumulative reward
        avantages = torch.tensor([trans["gae_avt"] for trans in self.buffer])
        
        if self.normalize_avt :
            avantages = (avantages - avantages.mean())/(avantages.std() + 1e-8)

        for trans,avt in zip(self.buffer,avantages):
            trans["avantage"] = avt         
        
        for ep in range(self.n_epoch):
            cumulative_entropy = 0
            cumulative_kl = 0
            cumulative_critic_loss = 0
            cumulative_actor_loss = 0
            index_permutation = np.random.permutation(np.arange(len(self.buffer)))
            n_batch = len(self.buffer) // self.batch_size
            for i in range(n_batch):
                ids = index_permutation[self.batch_size*i:self.batch_size*(i+1)]
                obs = torch.stack([self.buffer[k]["observation"] for k in ids])
                critic_target = torch.stack([self.buffer[k]["td_lam"] for k in ids])
                #critic_target = torch.tensor([self.buffer[k]["cumulative_reward"] for k in ids]).type(obs.type()).view(-1,1)
                critic = torch.tensor([self.buffer[k]["critic"] for k in ids]).type(obs.type()).view(-1,1)
                action_proba_log = torch.stack([self.buffer[k]["action_log_proba"] for k in ids])
                action = torch.stack([self.buffer[k]["action"] for k in ids])
                avantages = torch.stack([self.buffer[k]["avantage"] for k in ids])

                # optimize actor nn
                new_action_probas = self.actor(obs)
                new_distribution = Categorical(new_action_probas)
                new_action_proba_log = new_distribution.log_prob(action)
                entropy = -torch.mean(new_action_proba_log)
                ratios = torch.exp(new_action_proba_log - action_proba_log)
                surr1 = ratios * avantages
                if self.actor_clipping:
                    surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * avantages
                    actor_loss = - torch.min(surr1, surr2).mean() - self.w_entropy * entropy
                else :
                    actor_loss = - surr1.mean() - self.w_entropy * entropy
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                if self.grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_norm)
                self.actor_optimizer.step()
                     
                # optimize critic nn
                values = self.critic(obs)
                
                if self.value_clipping:
                    squared_diff = torch.square(values-critic_target)
                    clipped_squared_diff = torch.square(torch.clamp(values,critic-self.clip,critic+self.clip)-critic_target)
                    critic_loss = torch.max(squared_diff,clipped_squared_diff).mean() # openai value loss
                else :
                    critic_loss = torch.nn.functional.mse_loss(values, critic_target) # original ppo value loss
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()

                kl_estimation = ((ratios-1)-torch.log(ratios)).mean()

                cumulative_entropy += entropy.item()
                cumulative_kl += kl_estimation.item()
                cumulative_actor_loss += actor_loss.item()
                cumulative_critic_loss += critic_loss.item()
                
            cumulative_entropy /= n_batch
            cumulative_kl /= n_batch
            cumulative_actor_loss /= n_batch
            cumulative_critic_loss /= n_batch

        mean_total_reward = sum([trans["reward"] for trans in self.buffer])/len(self.episode_len)
        men_ep_len = sum(self.episode_len)/len(self.episode_len)
        print(f'Step {optim_step if optim_step is not None else 0:>3} : '
              + f'c_loss {cumulative_critic_loss:>7.1f}, a_loss {cumulative_actor_loss:>6.2f}, '
              #+ f'mean_td_lam {sum([trans["td_lam"] for trans in self.buffer])/len(self.episode_len):>5.0f}, '
              + f'm_t_rwd {mean_total_reward:>5.0f}, '
              + f'kl {cumulative_kl:>5.3f}, '
              + f'e {cumulative_entropy:>4.2f}, '
              + f'len {men_ep_len:>5.0f}, ')

        self.buffer = []
        self.episode_len = []
        self.episode_win = []
        
        return men_ep_len

agent = CustomPPO()

n_ep = 100
for optim_step in range(100):
    for ep in range(n_ep):
        observation,_ = env.reset()
        done = False
        step = 0
        while not done :
            action = agent.act(observation)
            observation, reward, done, truncated, info = env.step(action)
            if not done and step > 2_000:
                # timeout
                done = True

                #reward -= 20
            agent.got_reward(reward,done)
            #print(step, reward)
            step += 1
    men_ep_len = agent.optimize_policy(optim_step)
    if men_ep_len >= 2_000:
        break
    n_ep = int(1_000 / men_ep_len) + 1
print("Finished")

def show_episode(agent,n_episode=1):
    max_episode_len = 2_000
    list_reward = []
    frames = []
    for _ in range(n_episode):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            action = agent.act(obs)
            obs, reward, done, truncated, info = env.step(action)
            frame = env.render()
            frames.append(frame)
            if steps >= max_episode_len:
                done = True
            steps += 1
        list_reward.append(reward)
    print(list_reward)
    imageio.mimsave("animation.gif", frames, duration=len(frames)/1000, loop=0)
    return Image("animation.gif")

show_episode(agent)