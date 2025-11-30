import time
import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold, CallbackList
from loguru import logger

from environment_sb3 import RaiderSB3Env
from helpers.time import change_speed, get_timeout
from overlays.overlays import Overlay, OverlayType, cleanup_overlays
from ppo_agents import RaiderCnnExtractor
from models.ppo.raider_game.plot import TrainingPlotCallback
from shortcuts.shortcuts import ShortcutListener

class Agent:
    def __init__(self, name, map, override=False,
                 lr=None, ent_coef=None, n_steps=None,
                 gamma=None, gae_lambda=None):
        self.map_name = map
        self.lr = lr
        self.ent_coef = ent_coef
        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        path = f"checkpoints/ppo/{name}"
        path = f"checkpoints/ppo/{name}"
        # If a checkpoint with this name exists, rename it with an incrementing number
        self.name = name
        import os
        if os.path.exists(path):
            logger.warning(f"Checkpoint with name {name} already exists. {'Overriding it.' if override else 'Changing name.'}")
            if not override:
              i = 1
              while os.path.exists(f"checkpoints/ppo/{name}_{i}"):
                  i += 1
              new_path = f"checkpoints/ppo/{name}_{i}"
              os.rename(path, new_path)
              logger.warning(f"Renamed existing checkpoint to {name}_{i}")
              self.name = f"{name}_{i}"
        os.makedirs(path, exist_ok=True)
        self.path = path

        # Steps tracking
        self.step_history = []
        # Loss tracking
        self.loss_history = []               # total loss per optimizer step
        self.loss_components = {             # optional: track components
            "policy": [],
            "value": [],
            "entropy": [],
            "kl": [],
        }
    

    def train(self, total_timesteps=2e6):
        """
        Train the model and saves it automatically.

        Args:
            total_timestemps (int): Maximum number of timesteps to train on
        """
        grid_map_path = f"map_presets/{self.map_name}.csv"
        env = RaiderSB3Env(grid_map=grid_map_path)

        policy_kwargs = dict(
            features_extractor_class=RaiderCnnExtractor,
            features_extractor_kwargs=dict(features_dim=128),
        )

        model = PPO(
            "CnnPolicy",
            env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            learning_rate=self.lr if self.lr is not None else 1e-4,
            ent_coef=self.ent_coef if self.ent_coef is not None else 0.02,
            n_steps=self.n_steps if self.n_steps is not None else 4096,
            gamma=self.gamma if self.gamma is not None else 0.99,
            gae_lambda=self.gae_lambda if self.gae_lambda is not None else 0.95,
            batch_size=64,
            n_epochs=10,
            clip_range=0.2,
            target_kl=0.02,
            device="auto",
        )


        logger.info("Starting training...")

        # eval env, same wrapper config
        eval_env = RaiderSB3Env(grid_map=grid_map_path)

        # stop when mean reward is good enough, adjust the threshold to your reward scale
        callback_on_best = StopTrainingOnRewardThreshold(
            # No exit doesn't reward anything
            reward_threshold= -6 if self.map_name == "noexit" else 55.0,
            verbose=1,
        )

        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=self.path,
            log_path=f"{self.path}/logs",
            eval_freq=5_000,
            n_eval_episodes=25,
            callback_on_new_best=callback_on_best,
            deterministic=True,
            render=False,
        )

        plot_callback = TrainingPlotCallback(
            log_dir=f"{self.path}/plots",
            name=self.name,
            verbose=1,
        )

        cb = CallbackList([eval_callback, 
                           plot_callback
                           ])


        model.learn(
            total_timesteps=total_timesteps,
            callback=cb,
            progress_bar=True,
        )

        logger.info("Training finished.")
        self._save(model)
        env.close()


    def _save(self, model):
        model.save(f"{self.path}/checkpoint")
        logger.info(f"Model saved to {self.path} directory.")


    def evaluate(self, num_episodes: int) -> float:
        """
        Evaluates the saved model

        Args:
            num_episodes (int): Number of episodes to evaluate.
        
        Returns:
            avg_reward (float): Average reward over the evaluation episodes.
        """
        logger.info("\nStarting evaluation run with rendering...")
        eval_env = RaiderSB3Env(grid_map=f"map_presets/{self.map_name}.csv", random_start=True)
        model_path = f"{self.path}/checkpoint"

        if not os.path.exists(f"{model_path}.zip"):
            logger.error(f"Model file {model_path}.zip not found.")
            return -1

        model = PPO.load(model_path, env=eval_env)
        logger.info("Model loaded for evaluation.")

        total_reward = 0
        obs, info = eval_env.reset()
        for _ in range(num_episodes):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            total_reward += reward

            if terminated or truncated:
                obs, info = eval_env.reset()

        eval_env.close()

        return total_reward / num_episodes


    def visualize(self):
        """
        Run a rollout using the current policy and visualize it.
        """
        logger.info("\nStarting evaluation run with rendering...")

        eval_env_human = RaiderSB3Env(grid_map=f"map_presets/{self.map_name}.csv", random_start=True)
        model_path = f"{self.path}/checkpoint"

        overlays: dict[OverlayType, Overlay] = {}

        # Env states
        speed_multiplier = 1.0
        is_paused = False
        is_monster_paused = False
        # create the shortcut listener
        listener = ShortcutListener()

        if not os.path.exists(f"{model_path}.zip"):
            logger.error(f"Model file {model_path}.zip not found.")
            return

        model = PPO.load(model_path, env=eval_env_human)
        logger.info("Model loaded for evaluation.")

        obs, info = eval_env_human.reset()
        exit_flag = False
        while not exit_flag:
            overlays = cleanup_overlays(overlays)

            for key in listener.pressed_keys():
                key = str(key).lower()
                if key == '-':
                    speed_multiplier = change_speed(speed_multiplier, -0.1)
                    overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
                elif key == '=':
                    speed_multiplier = change_speed(speed_multiplier, 0.1)
                    overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
                elif key == '0':
                    speed_multiplier = 1.0
                    overlays[OverlayType.SPEED] = Overlay(OverlayType.SPEED, f"x{speed_multiplier:.1f}")
                elif key in ['p', 'key.space']:
                    if is_paused:
                        is_paused = False
                        overlays[OverlayType.PAUSED] = Overlay(OverlayType.PAUSED, "RESUMED")
                    else:
                        is_paused = True
                        overlays[OverlayType.PAUSED] = Overlay(OverlayType.PAUSED, "PAUSED", duration_ms=None)
                elif key == 'm':
                    if is_monster_paused:
                        is_monster_paused = False
                        overlays[OverlayType.MONSTER_PAUSED] = Overlay(OverlayType.MONSTER_PAUSED, "MONSTERS RESUMED")
                    else:
                        is_monster_paused = True
                        overlays[OverlayType.MONSTER_PAUSED] = Overlay(OverlayType.MONSTER_PAUSED, "MONSTERS PAUSED", duration_ms=None)
                elif key in ['q', 'Q', 'key.esc']:
                    exit_flag = True
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env_human.step_viz(action, is_paused, is_monster_paused)
            eval_env_human.render_viz(overlays)
            if terminated or truncated:
                obs, info = eval_env_human.reset()
            time.sleep(get_timeout(speed_multiplier))

        eval_env_human.close()