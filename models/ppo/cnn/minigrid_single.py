import gymnasium as gym
import minigrid
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold

import torch as th
from torch import nn
import os

import torch

class MinigridFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.Space, features_dim: int = 512, normalized_image: bool = False) -> None:
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 16, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(16, 32, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (2, 2)),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))

from stable_baselines3.common.callbacks import BaseCallback

class StopOnSolvedCallback(BaseCallback):
    def __init__(self, reward_threshold: float = 0.9, patience: int = 10, verbose=1):
        super().__init__(verbose)
        self.reward_threshold = reward_threshold
        self.patience = patience
        self.counter = 0
        self.solved = False

    def _on_step(self) -> bool:
        return not self.solved

    def _on_rollout_end(self) -> bool:
        print("ON STEP CALLED")
        # "rollout/ep_rew_mean" is what SB3 logs in the progress
        ep_rew_mean = self.logger.name_to_value.get("rollout/ep_rew_mean")
        print(self.logger.name_to_value, ep_rew_mean)
        if ep_rew_mean is None:
            return


        if ep_rew_mean >= self.reward_threshold:
            print("INCEREASING COUNTER")
            self.counter += 1
        else:
            print("RESETTING")
            self.counter = 0

        if self.verbose and self.counter == 1:
            print(f"Hit reward {ep_rew_mean:.3f}, solving counter started")


        # stop after it has been above threshold for `patience` iterations
        if not self.solved and self.counter >= self.patience:
            self.solved = True


# --- Main Script ---
if __name__ == '__main__':
    # Configuration
    ENV_ID = "MiniGrid-Empty-8x8-v0"
    MODEL_PATH = "ppo_minigrid"
    TOTAL_TIMESTEPS = 2e5 # 2e5 from the docs example

    # 1. Setup Environment
    # The base env returns a Dict observation space with 'image', 'direction', 'mission'
    env = gym.make(ENV_ID, render_mode="rgb_array")
    # This wrapper converts the Dict observation space to a simple Box space (just the 'image' array)
    env = ImgObsWrapper(env) 

    # 2. Define Policy Keywords for the custom CNN
    policy_kwargs = dict(
        features_extractor_class=MinigridFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=128),
    )

    # 3. Initialize and Train the model
    model = PPO(
        "CnnPolicy",           # Use CnnPolicy now that ImgObsWrapper makes it a Box space
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device="auto"
    )
    
    print(f"Starting training for {ENV_ID}...")
    # callback = StopOnSolvedCallback(reward_threshold=0.9, patience=5)

    # Use deterministic actions for evaluation
    eval_env = gym.make(ENV_ID, render_mode="rgb_array")
    eval_env = ImgObsWrapper(eval_env) 
    callback_on_best = StopTrainingOnRewardThreshold(reward_threshold=0.95, verbose=1)
    eval_callback = EvalCallback(eval_env, best_model_save_path="./logs/",
                             log_path="./logs/", eval_freq=1000,
                             n_eval_episodes=20,
                             callback_on_new_best=callback_on_best,
                             deterministic=False, render=False)

    model.learn(total_timesteps=TOTAL_TIMESTEPS,
                callback=eval_callback,
                progress_bar=True)
    print("Training finished.")

    # 4. Save the model
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    env.close()
    
    # --- Evaluation ---
    print("\nStarting evaluation...")

    # Create a new environment for rendering, using render_mode="human"
    eval_env_human = gym.make(ENV_ID, render_mode="human")
    eval_env_human = ImgObsWrapper(eval_env_human)

    # Load the trained model
    if os.path.exists(f"{MODEL_PATH}.zip"):
        # We must delete the old model object for a true load test
        del model 
        model = PPO.load(MODEL_PATH, env=eval_env_human)
        print("Model loaded for evaluation.")

        # Test the trained agent
        obs, info = eval_env_human.reset()
        for _ in range(1000):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env_human.step(action)
            
            if terminated or truncated:
                obs, info = eval_env_human.reset()
        
        eval_env_human.close()
        print("Evaluation complete.")

    else:
        print(f"Model file {MODEL_PATH}.zip not found.")
