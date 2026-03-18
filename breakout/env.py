import ale_py
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)

# Atari environments return raw 210x160 RGB screenshots. Unlike simpler envs
# (CartPole, LunarLander) where obs is a clean numeric vector, Atari pixels are
# high-dimensional, noisy, and missing temporal info. These wrappers are standard
# preprocessing to make the pixel input tractable for a CNN-based DQN.


class FireResetWrapper(gym.Wrapper):
    """Breakout won't start until you press FIRE. Without this, an untrained
    agent might never discover it needs to press FIRE and would just see a
    static screen forever."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(1)  # FIRE
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        return obs, info


class MaxAndSkipWrapper(gym.Wrapper):
    """The game runs at 60fps but consecutive frames are nearly identical.
    Repeating the same action for 4 frames and only deciding every 4th frame
    speeds up training ~4x. Takes the pixel-wise max of the last 2 frames
    because some Atari games flicker sprites on alternate frames (hardware
    limitation of the original Atari 2600), which would make objects disappear."""

    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        self._obs_buffer = np.zeros(
            (2,) + env.observation_space.shape, dtype=np.uint8
        )

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        for i in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if i == self._skip - 2:
                self._obs_buffer[0] = obs
            if i == self._skip - 1:
                self._obs_buffer[1] = obs
            total_reward += reward
            if terminated or truncated:
                break
        max_frame = self._obs_buffer.max(axis=0)
        return max_frame, total_reward, terminated, truncated, info


class PreprocessFrameWrapper(gym.ObservationWrapper):
    """Color doesn't matter for Breakout. Shrinking to 84x84 grayscale massively
    reduces input size (210x160x3 = 100k values -> 84x84 = 7k)."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(84, 84), dtype=np.uint8
        )

    def observation(self, obs):
        import cv2

        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized


class FrameStackWrapper(gym.Wrapper):
    """A single image is ambiguous — is the ball going up or down? Stacking 4
    frames gives the CNN temporal information without needing a recurrent network."""

    def __init__(self, env, n_frames=4):
        super().__init__(env)
        self.n_frames = n_frames
        self.frames = np.zeros(
            (n_frames,) + env.observation_space.shape, dtype=np.uint8
        )
        low = np.repeat(
            env.observation_space.low[np.newaxis, ...], n_frames, axis=0
        )
        high = np.repeat(
            env.observation_space.high[np.newaxis, ...], n_frames, axis=0
        )
        self.observation_space = gym.spaces.Box(
            low=low, high=high, dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for i in range(self.n_frames):
            self.frames[i] = obs
        return self.frames.copy(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames = np.roll(self.frames, shift=-1, axis=0)
        self.frames[-1] = obs
        return self.frames.copy(), reward, terminated, truncated, info


def make_env(render_mode=None):
    """Create a fully wrapped Breakout environment.

    Returns an env with observation shape (4, 84, 84) — 4 stacked grayscale frames.
    """
    env = gym.make("ALE/Breakout-v5", render_mode=render_mode)
    env = MaxAndSkipWrapper(env, skip=4)
    env = FireResetWrapper(env)
    env = PreprocessFrameWrapper(env)
    env = FrameStackWrapper(env, n_frames=4)
    return env


def make_vectorized_env(num_envs=8):
    """Create multiple Breakout environments running in parallel.

    Each env runs in its own process. Returns observations shaped
    (num_envs, 4, 84, 84) and accepts batched actions of shape (num_envs,).
    """
    return gym.vector.AsyncVectorEnv(
        [lambda: make_env() for _ in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
