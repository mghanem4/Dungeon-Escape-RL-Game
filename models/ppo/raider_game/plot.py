
# ============================================================
# Training plot callback
# ============================================================

import os
from matplotlib import pyplot as plt
from loguru import logger
from stable_baselines3.common.callbacks import BaseCallback


class TrainingPlotCallback(BaseCallback):
    """
    Collect loss, episode reward, and episode length during training
    and continuously overwrite PNGs on disk.
    """

    def __init__(
        self,
        log_dir: str,
        name: str,
        plot_every_episodes: int = 20,
        plot_every_steps: int = 10_000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.name = name
        self.plot_every_episodes = plot_every_episodes
        self.plot_every_steps = plot_every_steps

        self.loss_steps = []
        self.loss_values = []

        # self.ep_indices = []
        # self.ep_rewards = []
        # self.ep_lengths = []

        self._last_plot_ep = 0
        self._last_plot_step = 0
        # for dedup / per-update logging
        self.last_update_idx = -1
        self.last_logged_loss = None

    def _on_step(self) -> bool:
        # episode info
        # infos = self.locals.get("infos", [])
        # for info in infos:
        #     if "episode" in info:
        #         ep_info = info["episode"]
        #         self.ep_rewards.append(ep_info["r"])
        #         self.ep_lengths.append(ep_info["l"])
        #         self.ep_indices.append(len(self.ep_rewards))

        # loss
        loss = self.logger.name_to_value.get("train/loss")
        cur_update = getattr(self.model, "_n_updates", None)

        if loss is not None and cur_update is not None:
            loss = float(loss)
            if cur_update != self.last_update_idx or loss != self.last_logged_loss:
                self.loss_steps.append(int(self.num_timesteps))
                self.loss_values.append(loss)
                self.last_logged_loss = loss
                self.last_update_idx = cur_update

        # decide if we should replot
        should_update = False
        # if (
        #     self.ep_indices
        #     and len(self.ep_indices) - self._last_plot_ep >= self.plot_every_episodes
        # ):
        #     should_plot = True
        #     self._last_plot_ep = len(self.ep_indices)

        if (
            self.loss_steps
            and self.num_timesteps - self._last_plot_step >= self.plot_every_steps
        ):
            should_update = True
            self._last_plot_step = self.num_timesteps

        if should_update:
            self._plot_all()
            self._save_plot_data()

        return True

    def _plot_all(self):
        os.makedirs(self.log_dir, exist_ok=True)

        # loss
        if self.loss_values:
            plt.figure()
            plt.plot(self.loss_steps, self.loss_values)
            plt.xlabel("Timesteps")
            plt.ylabel("Loss")
            plt.title(f"PPO training loss - {self.name}")
            plt.tight_layout()
            plt.savefig(os.path.join(self.log_dir, "loss.png"))
            plt.close()
            if self.verbose:
                logger.debug("Updated loss.png")

        # # episode reward
        # if self.ep_rewards:
        #     plt.figure()
        #     plt.plot(self.ep_indices, self.ep_rewards)
        #     plt.xlabel("Episode")
        #     plt.ylabel("Reward")
        #     plt.title(f"Training episode rewards - {self.name}")
        #     plt.tight_layout()
        #     plt.savefig(os.path.join(self.log_dir, "episode_reward.png"))
        #     plt.close()
        #     if self.verbose:
        #         logger.debug("Updated episode_reward.png")

        # # episode length
        # if self.ep_lengths:
        #     plt.figure()
        #     plt.plot(self.ep_indices, self.ep_lengths)
        #     plt.xlabel("Episode")
        #     plt.ylabel("Episode length")
        #     plt.title(f"Training episode lengths - {self.name}")
        #     plt.tight_layout()
        #     plt.savefig(os.path.join(self.log_dir, "episode_length.png"))
        #     plt.close()
        #     if self.verbose:
        #         logger.debug("Updated episode_length.png")
    
    def _save_plot_data(self) -> None:
        # Save loss data to a CSV file
        if self.loss_values:
            import pandas as pd
            df = pd.DataFrame({
                'timesteps': self.loss_steps,
                'loss': self.loss_values
            })
            df.to_csv(os.path.join(self.log_dir, "loss_data.csv"), index=False)
            if self.verbose:
                logger.debug("Saved loss data to loss_data.csv")

    def _on_training_end(self) -> None:
        # final refresh to be safe
        self._plot_all()
        self._save_plot_data()
