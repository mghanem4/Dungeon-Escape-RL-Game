import torch as th
from torch import nn
from gymnasium import spaces

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# ============================================================
# CNN Feature Extractor compatible with SB3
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