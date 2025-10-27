import time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random
import torch
from torch import nn
import torch.nn.functional as F
import environment as raiderEnv


# ------------------------------
# Replay Memory
# ------------------------------
# Define memory for Experience Replay
class ReplayMemory():
    def __init__(self, maxlen):
        self.memory = deque([], maxlen=maxlen)
    
    def append(self, transition):
        self.memory.append(transition)

    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)

    def __len__(self):
        return len(self.memory)
# Define model
class DQN(nn.Module):
    def __init__(self, in_states, h1_nodes, out_actions):
        super().__init__()

        # Define network layers
        self.fc1 = nn.Linear(in_states, h1_nodes)   # first fully connected layer
        self.out = nn.Linear(h1_nodes, out_actions) # ouptut layer w

    def forward(self, x):
        x = F.relu(self.fc1(x)) # Apply rectified linear unit (ReLU) activation
        x = self.out(x)         # Calculate output
        return x

class RaiderDQL():
    # Hyperparameters (adjustable)
    learning_rate_a = 0.001         # learning rate (alpha)
    discount_factor_g = 0.9         # discount rate (gamma)    
    network_sync_rate = 10          # number of steps the agent takes before syncing the policy and target network
    replay_memory_size = 1000       # size of replay memory
    mini_batch_size = 32            # size of the training data set sampled from the replay memory

    # Neural Network
    loss_fn = nn.MSELoss()          # NN Loss function. MSE=Mean Squared Error can be swapped to something else.
    optimizer = None                # NN Optimizer. Initialize later.

    ACTIONS = ['UP','DOWN','LEFT','RIGHT','UPLEFT','UPRIGHT','DOWNLEFT','DOWNRIGHT']  # length 8

    # Train the FrozeLake environment
    def train(self, episodes, render=False):
        # Create RaiderGame instance
        env = raiderEnv.RaiderGame(grid_map='map_presets/nowalls.csv')

        num_states = env.observation_space.shape[0] # 20
        num_actions = env.raider_action_space.n     # 8
        
        memory = ReplayMemory(self.replay_memory_size)

        # Create policy and target network. Number of nodes in the hidden layer can be adjusted.
        policy_dqn = DQN(in_states=num_states, h1_nodes=(num_states*2), out_actions=num_actions)
        target_dqn = DQN(in_states=num_states, h1_nodes=(num_states*2), out_actions=num_actions)

        # Make the target and policy networks the same (copy weights/biases from one network to the other)
        target_dqn.load_state_dict(policy_dqn.state_dict())

        # print('Policy (random, before training):')
        # self.print_dqn(policy_dqn)

        # Policy network optimizer. "Adam" optimizer can be swapped to something else. 
        self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate_a)

        # List to keep track of rewards collected per episode. Initialize list to 0's.
        rewards_per_episode = np.zeros(episodes)

        # List to keep track of epsilon decay
        epsilon_history = []

        # Track number of steps taken. Used for syncing policy => target network.
        step_count=0
        
        epsilon = 1
        minimum_epsilon = 0.01
        epsilon_decay = 1/episodes

        for i in range(episodes):
            # print(f"Episode: {i+1}/{episodes}")
            # TODO:
            state = env.reset()  # Initialize to state 0
            # print(state)
            terminated = False      # True when agent falls in hole or reached goal
            truncated = False       # True when agent takes more than 200 actions    
            ep_return = 0.0         # reward return per episode
            # Agent navigates map until it falls into hole/reaches goal (terminated), or has taken 200 actions (truncated).
            while(not terminated and not truncated):
                # Select action based on epsilon-greedy
                if random.uniform(0,1) < epsilon:
                    # select random action
                    action = env.action_space.sample() # 8 actions
                else:
                    # select best action            
                    with torch.no_grad():
                        # action = policy_dqn(self.state_to_dqn_input(state, num_states)).argmax().item()
                        state_t = torch.as_tensor(state, dtype=torch.float32)  # state is a 1D np array/list
                        q = policy_dqn(state_t)                                 # shape (1, A)
                        # print(f"\nfull q before best action: {q}\n")
                        action = int(np.argmax(q, axis=0))
                        # print(f'\nBEST ACTION: {action}\n')

                # Execute action
                new_state,reward,truncated,terminated,_ = env.step([action])
                # print('new state:',new_state)
                # Save experience into memory
                memory.append((state, action, new_state, reward, terminated)) 

                # Move to the next state
                state = new_state

                # Increment step counter
                step_count+=1

                ep_return += reward[0]

                if render:
                    env.render(env.grid)
                    time.sleep(0.1)
            rewards_per_episode[i] = ep_return

            # Check if enough experience has been collected and if at least 1 reward has been collected
            print(f"len(memory): {len(memory) > self.mini_batch_size}, sum rewards: {np.sum(rewards_per_episode)}")
            if len(memory)>self.mini_batch_size:
                mini_batch = memory.sample(self.mini_batch_size)
                self.optimize(mini_batch, policy_dqn, target_dqn)

                # Copy policy network to target network after a certain number of steps
                if step_count > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    step_count=0
            
            epsilon = max(epsilon - epsilon_decay, minimum_epsilon)
            
            epsilon_history.append(epsilon)

        # Close environment
        env.close()

        # Save policy
        torch.save(policy_dqn.state_dict(), "raider_dql.pt")

        # Create new graph 
        plt.figure(1)

        # Plot average rewards (Y-axis) vs episodes (X-axis)
        sum_rewards = np.zeros(episodes)
        for x in range(episodes):
            sum_rewards[x] = np.sum(rewards_per_episode[max(0, x-100):(x+1)])
        plt.subplot(121) # plot on a 1 row x 2 col grid, at cell 1
        plt.plot(sum_rewards)
        plt.title("Reward per Episode")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        
        # Plot epsilon decay (Y-axis) vs episodes (X-axis)
        plt.subplot(122) # plot on a 1 row x 2 col grid, at cell 2
        plt.plot(epsilon_history)
        plt.title("Epsilon per Episode")
        plt.xlabel("Episode")
        plt.ylabel("Epsilon")
        
        # Save plots
        plt.savefig('raider_dql.png')

    # Optimize policy network
    def optimize(self, mini_batch, policy_dqn:DQN, target_dqn:DQN):

        # Get number of input nodes
        num_states = policy_dqn.fc1.in_features

        current_q_list = []
        target_q_list = []

        # TODO: vectorize this, and compute loss once from this, log losses (make a plot)
        for state, action, new_state, reward, terminated in mini_batch:

            state_t      = torch.as_tensor(state, dtype=torch.float32)
            next_state_t = torch.as_tensor(new_state, dtype=torch.float32)

            with torch.no_grad():
                if terminated:
                    target_val = torch.as_tensor(reward, dtype=torch.float32)
                else:
                    target_val = torch.as_tensor(
                        reward + self.discount_factor_g * torch.max(target_dqn(next_state_t)),
                        dtype=torch.float32
                    )

            current_q = policy_dqn(state_t)           # shape (A,)
            target_q  = current_q.clone().detach()
            target_q[action] = target_val             # only update the taken action
            current_q_list.append(current_q)
            target_q_list.append(target_q)

            # Compute loss for the whole minibatch
            loss = self.loss_fn(torch.stack(current_q_list), torch.stack(target_q_list))

            # Optimize the model
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    # Run the RaiderGame environment with the learned policy
    def test(self, episodes):
        # Create RaiderGame instance
        env = raiderEnv.RaiderGame(grid_map='map_presets/nowalls.csv')
        num_states = env.observation_space.shape[0]
        num_actions = env.raider_action_space.n    # 8

        # Load learned policy
        policy_dqn = DQN(in_states=num_states, h1_nodes=(num_states*2), out_actions=num_actions) 
        policy_dqn.load_state_dict(torch.load("raider_dql.pt"))
        policy_dqn.eval()    # switch model to evaluation mode

        for i in range(episodes):
            state = env.reset()  # Initialize to state 0
            terminated = False      # True when agent falls in hole or reached goal
            truncated = False       # True when agent takes more than 200 actions            

            # Agent navigates map until it falls into a hole (terminated), reaches goal (terminated), or has taken 200 actions (truncated).
            while(not terminated and not truncated):  
                # Select best action   
                with torch.no_grad():
                    # action = policy_dqn(self.state_to_dqn_input(state, num_states)).argmax().item()
                    state_t = torch.as_tensor(state, dtype=torch.float32)
                    action = int(torch.argmax(policy_dqn(state_t)).item())

                # Execute action
                state,reward,truncated,terminated,_= env.step([action])
                env.render(env.grid)
                time.sleep(0.1)
        env.close()

    # Print DQN: state, best action, q values
    def print_dqn(self, dqn:DQN):
        # Get number of input nodes
        num_states = dqn.fc1.in_features

        # Loop each state and print policy to console
        for s in range(num_states):
            #  Format q values for printing
            q_values = ''
            for q in dqn(self.state_to_dqn_input(s, num_states)).tolist():
                q_values += "{:+.2f}".format(q)+' '  # Concatenate q values, format to 2 decimals
            q_values=q_values.rstrip()              # Remove space at the end

            # Map the best action to L D R U
            best_action = self.ACTIONS[dqn(self.state_to_dqn_input(s, num_states)).argmax()]

            # Print policy in the format of: state, action, q values
            # The printed layout matches the RaiderGame map.
            print(f'{s:02},{best_action},[{q_values}]', end=' ')         
            if (s+1)%4==0:
                print() # Print a newline every 4 states

if __name__ == '__main__':
    dungeon_raider = RaiderDQL()
    dungeon_raider.train(10000)
    dungeon_raider.test(1)
