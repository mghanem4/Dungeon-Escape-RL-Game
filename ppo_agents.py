import time
import os

import gymnasium as gym
from gymnasium import spaces

import torch as th
from torch import nn

from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.env_util import make_vec_env

from environment_sb3 import RaiderSB3Env


# ============================================================
# 1. CNN Feature Extractor compatible with SB3
# ============================================================

class RaiderCnnExtractor(BaseFeaturesExtractor):
    """
    Simple CNN feature extractor for full grid observation.

    Expects observation_space to be a Box with shape (C, H, W).
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        # Important: call BaseFeaturesExtractor init so SB3 knows features_dim
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute the number of features after the conv layers
        with th.no_grad():
            # observation_space.sample() -> shape (C, H, W)
            sample = th.as_tensor(observation_space.sample()[None]).float()  # (1, C, H, W)
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

        # SB3 reads `features_dim` from this attribute
        self._features_dim = features_dim

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # observations: (batch, C, H, W)
        return self.linear(self.cnn(observations))


# ============================================================
# 2. PPO training with multiple environments
# ============================================================

if __name__ == "__main__":
    # config
    MAP_NAME = "grid"  # change to your map name base (without .csv)
    GRID_MAP_PATH = f"map_presets/{MAP_NAME}.csv"

    MODEL_PATH = f"ppo_raider_{MAP_NAME}"
    TOTAL_TIMESTEPS = int(2e6)

    # number of parallel envs
    N_ENVS = 12

    def make_raider_env():
        return RaiderSB3Env(grid_map=GRID_MAP_PATH)

    # Vectorized training env
    env = make_vec_env(make_raider_env, n_envs=N_ENVS)

    policy_kwargs = dict(
        features_extractor_class=RaiderCnnExtractor,
        features_extractor_kwargs=dict(features_dim=128),
    )

    model = PPO(
        "CnnPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device="auto",
        # You can tune these for vector envs if you want
        # n_steps=2048,  # per env
        # batch_size=64,
    )

    print("Starting training...")

    # eval env as VecEnv with single env inside (what EvalCallback expects)
    eval_env = make_vec_env(make_raider_env, n_envs=1)

    # stop when mean reward is good enough, adjust the threshold to your reward scale
    callback_on_best = StopTrainingOnRewardThreshold(
        reward_threshold=15.0,  # tweak based on your rewards.yaml
        verbose=1,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./logs_raider/",
        log_path="./logs_raider/",
        eval_freq=max(10_000 // N_ENVS, 1),
        n_eval_episodes=25,
        callback_on_new_best=callback_on_best,
        deterministic=True,
        render=False,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=eval_callback,
        progress_bar=True,
    )

    print("Training finished.")

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}.zip")
    env.close()
    eval_env.close()

    # ========================================================
    # Evaluation with human render
    # ========================================================
    print("\nStarting evaluation run with rendering...")

    # plain single env for visual rollouts
    eval_env_human = RaiderSB3Env(grid_map=GRID_MAP_PATH)

    if os.path.exists(f"{MODEL_PATH}.zip"):
        del model
        model = PPO.load(MODEL_PATH, env=eval_env_human)
        print("Model loaded for evaluation.")

        obs, info = eval_env_human.reset()
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env_human.step(action)
            eval_env_human.render()
            if terminated or truncated:
                obs, info = eval_env_human.reset()
            time.sleep(0.01)

        eval_env_human.close()
        print("Evaluation complete.")
    else:
        print(f"Model file {MODEL_PATH}.zip not found.")
