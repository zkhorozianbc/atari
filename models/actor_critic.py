import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Combined actor-critic network for Atari games.

    Input: (batch, 4, 84, 84) stacked grayscale frames.
    Output: action distribution (actor) + state value V(s) (critic).

    Shared conv backbone with separate actor and critic heads.
    Used by A2C and PPO.
    """

    def __init__(self, n_actions: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        # 64 * 7 * 7 = 3136 after conv layers on 84x84 input
        self.actor = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor):
        x = x.float() / 255.0
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        dist = Categorical(logits=self.actor(x))
        value = self.critic(x).squeeze(-1)
        return dist, value
