import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    """Dueling DQN for Atari games.

    Input: (batch, 4, 84, 84) stacked grayscale frames.
    Output: Q-values for each action.

    Splits into value V(s) and advantage A(s,a) streams after the conv layers.
    Q(s,a) = V(s) + A(s,a) - mean(A(s,:))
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
        self.value_stream = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize pixel values to [0, 1]
        x = x.float() / 255.0
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        value = self.value_stream(x)
        advantage = self.advantage_stream(x)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class ReplayBuffer:
    """Fixed-size circular replay buffer for experience replay."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """Prioritized replay buffer with numpy array storage and iterative sum tree.

    Uses 1-indexed sum tree (leaves at [capacity, 2*capacity)) with iterative
    propagation/retrieval. Stores transitions in pre-allocated numpy arrays
    instead of Python lists.
    """

    def __init__(self, capacity: int, obs_shape=(4, 84, 84), alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.max_priority = 1.0
        self.write_idx = 0
        self.size = 0

        # Round up to next power of 2 for correct tree structure
        self.tree_capacity = 1
        while self.tree_capacity < capacity:
            self.tree_capacity *= 2

        # Pre-allocated numpy arrays
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        # 1-indexed sum tree: leaves at [tree_capacity, 2*tree_capacity)
        # Min tree in parallel for IS weight normalization
        self.tree = np.zeros(2 * self.tree_capacity)
        self.min_tree = np.full(2 * self.tree_capacity, float('inf'))

    def _propagate(self, idx):
        """Iteratively update sum and min trees from leaf to root."""
        idx //= 2
        while idx >= 1:
            self.tree[idx] = self.tree[2 * idx] + self.tree[2 * idx + 1]
            self.min_tree[idx] = min(self.min_tree[2 * idx], self.min_tree[2 * idx + 1])
            idx //= 2

    def _retrieve(self, value):
        """Iteratively find the leaf whose prefix sum contains value."""
        idx = 1
        while idx < self.tree_capacity:
            left = 2 * idx
            if value < self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = left + 1
        return idx - self.tree_capacity  # convert to data index

    def push(self, state, action, reward, next_state, done):
        idx = self.write_idx
        self.obs[idx] = state
        self.next_obs[idx] = next_state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = done

        tree_idx = idx + self.tree_capacity
        priority = self.max_priority ** self.alpha
        self.tree[tree_idx] = priority
        self.min_tree[tree_idx] = priority
        self._propagate(tree_idx)

        self.write_idx = (idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, beta=0.4):
        """Stratified sampling with importance sampling weights."""
        indices = np.zeros(batch_size, dtype=np.int32)
        total = self.tree[1]  # root = total priority
        segment = total / batch_size

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            value = np.random.uniform(low, high)
            indices[i] = self._retrieve(value)

        # Fetch data via numpy fancy indexing
        states = self.obs[indices]
        next_states = self.next_obs[indices]
        actions = self.actions[indices]
        rewards = self.rewards[indices]
        dones = self.dones[indices]

        # Importance sampling weights (normalized by global min priority)
        tree_indices = indices + self.tree_capacity
        priorities = self.tree[tree_indices]
        sampling_probs = priorities / total
        min_prob = self.min_tree[1] / total
        max_weight = (self.size * min_prob) ** (-beta)
        weights = (self.size * sampling_probs) ** (-beta)
        weights /= max_weight

        return (
            states,
            actions,
            rewards,
            next_states,
            dones,
            tree_indices,
            weights.astype(np.float32),
        )

    def update_priorities(self, tree_indices, td_errors):
        for tree_idx, td_error in zip(tree_indices, td_errors):
            raw_priority = abs(td_error) + 1e-6
            self.max_priority = max(self.max_priority, raw_priority)
            priority = raw_priority ** self.alpha
            self.tree[tree_idx] = priority
            self.min_tree[tree_idx] = priority
            self._propagate(tree_idx)

    def __len__(self):
        return self.size
