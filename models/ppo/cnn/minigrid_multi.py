import os
import gymnasium as gym
import minigrid
import numpy as np
import torch
from torch import nn

from minigrid.wrappers import (
    ImgObsWrapper,
    RGBImgPartialObsWrapper,
    PositionBonus,   # optional exploration bonus
)
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecMonitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


ENV_ID = "MiniGrid-Empty-8x8-v0"
MODEL_PATH = "ppo_minigrid_empty8_multi_env"


# ===== Custom MiniGrid feature extractor (same as docs) =====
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


# ===== VecEnv builder (with proper pixel obs + optional exploration bonus) =====
def make_minigrid_vec_env(
    env_id: str = ENV_ID,
    n_envs: int = 12,
    seed: int = 0,
):
    # env_id can be a callable in make_vec_env
    def _make_env():
        env = gym.make(env_id)
        # Turn symbolic grid into actual pixels
        env = RGBImgPartialObsWrapper(env)   # (H,W,3) RGB
        env = ImgObsWrapper(env)             # strip mission, return just image
        # Add a tiny exploration bonus so agent actually moves around
        env = PositionBonus(env)
        return env

    vec_env = make_vec_env(
        _make_env,
        n_envs=n_envs,
        seed=seed,
    )
    vec_env = VecMonitor(vec_env)
    return vec_env


if __name__ == "__main__":
    policy_kwargs = dict(
        features_extractor_class=MinigridFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=128),
    )

    # ===== 1. Multi env training =====
    train_env = make_minigrid_vec_env(ENV_ID, n_envs=8, seed=0)

    model = PPO(
        "CnnPolicy",
        train_env,
        policy_kwargs=policy_kwargs,
        verbose=1,
    )

    model.learn(total_timesteps=int(1e6), progress_bar=True)

    model.save(MODEL_PATH)
    train_env.close()
    del model

    # ===== 2. Visual evaluation =====
    eval_env_human = gym.make(ENV_ID, render_mode="human")
    eval_env_human = RGBImgPartialObsWrapper(eval_env_human)
    eval_env_human = ImgObsWrapper(eval_env_human)

    try:
        if os.path.exists(f"{MODEL_PATH}.zip"):
            model = PPO.load(MODEL_PATH, env=eval_env_human)
            print("Model loaded for visual evaluation.")

            obs, info = eval_env_human.reset()
            for _ in range(2000):
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = eval_env_human.step(action)

                if terminated or truncated:
                    obs, info = eval_env_human.reset()
        else:
            print(f"Could not find saved model at {MODEL_PATH}.zip")
    finally:
        eval_env_human.close()
