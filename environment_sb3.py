import numpy as np
import gymnasium as gym
from gymnasium import spaces

import pygame  # for rendering window

from environment import RaiderGame  # your custom env above


# ============================================================
# 1. SB3 compatible wrapper for RaiderGame
# ============================================================

class RaiderSB3Env(gym.Env):
    """
    Stable Baselines 3 compatible wrapper around RaiderGame.

    It exposes a standard Gymnasium API:
      - reset() -> (obs, info)
      - step(action) -> (obs, reward, terminated, truncated, info)

    It uses a single raider agent and returns its reward.
    """

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        grid_map: str,
        max_timesteps: int = 500,
        random_start: bool = True,
    ):
        super().__init__()

        self.game = RaiderGame(
            grid_map=grid_map,
            max_timesteps=max_timesteps,
            random_start=random_start,
            is_using_full_observation=True,
            rewards_path='rewards-ppo.yaml'
        )

        # Single raider, Discrete(8) actions
        self.action_space = spaces.Discrete(8)

        # Infer observation space from one sample observation
        sample = self.game.update_full_observation()  # (H, W, C)
        h, w, c = sample.shape
        # CnnPolicy expects channel first (C, H, W)
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(c, h, w),
            dtype=np.uint8,
        )

    def _get_obs(self):
        obs = self.game.update_full_observation()  # (H, W, C)
        obs = np.transpose(obs, (2, 0, 1))        # (C, H, W)
        obs = obs.astype(self.observation_space.dtype)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.game.reset(random_start=True)
        obs = np.transpose(obs, (2, 0, 1))
        obs = obs.astype(self.observation_space.dtype)
        info = {}
        return obs, info

    def step(self, action):
        # SB3 gives scalar or 0d array, convert to int
        action = int(action)

        grid, obs_raw, monsterside_vision, (monster_reward, raider_reward), positions, truncated, terminated, info = \
            self.game.step([action])

        obs = self._get_obs()
        reward = float(raider_reward[0]) if len(raider_reward) > 0 else 0.0

        terminated = bool(terminated)
        truncated = bool(truncated)
        if info is None:
            info = {}
        return obs, reward, terminated, truncated, info


    def step_viz(self, action, is_paused, is_monster_paused):
        # SB3 gives scalar or 0d array, convert to int
        action = int(action)

        grid, obs_raw, monsterside_vision, (monster_reward, raider_reward), positions, truncated, terminated, info = \
            self.game.step([action], is_paused=is_paused, is_monster_paused=is_monster_paused)

        obs = self._get_obs()
        reward = float(raider_reward[0]) if len(raider_reward) > 0 else 0.0

        terminated = bool(terminated)
        truncated = bool(truncated)
        if info is None:
            info = {}
        return obs, reward, terminated, truncated, info

    def render(self):
        # Use internal grid and RaiderGame render
        self.game.render(self.game.grid)
    
    def render_viz(self, overlays):
        self.game.render(self.game.grid, overlays=overlays)

    def close(self):
        if self.game.pygame_initialized:
            pygame.quit()