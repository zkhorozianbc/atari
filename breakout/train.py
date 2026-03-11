import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from breakout.env import make_vectorized_env
from models.dqn import DQN, ReplayBuffer

# --- Hyperparameters ---
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
GAMMA = 0.99
BUFFER_SIZE = 100_000
MIN_BUFFER_SIZE = 10_000  # Start training after this many transitions
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY_STEPS = 100_000
TARGET_UPDATE_FREQ = 1_000  # Steps between target network updates
TOTAL_STEPS = 1_000_000  # Total env transitions across all envs
LOG_FREQ = 10  # Log every N episodes
SAVE_FREQ = 100_000  # Save checkpoint every N steps
NUM_ENVS = 8  # Parallel environments


def compute_epsilon(step):
    fraction = min(1.0, step / EPSILON_DECAY_STEPS)
    return EPSILON_START + fraction * (EPSILON_END - EPSILON_START)


def select_actions(obs, policy_net, epsilon, n_actions, device):
    """Epsilon-greedy action selection for a batch of observations."""
    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.uint8, device=device)
        greedy_actions = policy_net(obs_t).argmax(dim=1).cpu().numpy()
    # Per-env random exploration
    random_mask = np.random.random(len(obs)) < epsilon
    random_actions = np.random.randint(n_actions, size=len(obs))
    return np.where(random_mask, random_actions, greedy_actions)


def train_step(policy_net, target_net, replay_buffer, optimizer, device):
    states, actions, rewards, next_states, dones = replay_buffer.sample(BATCH_SIZE)

    states_t = torch.tensor(states, dtype=torch.uint8, device=device)
    actions_t = torch.tensor(actions, dtype=torch.long, device=device)
    rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
    next_states_t = torch.tensor(next_states, dtype=torch.uint8, device=device)
    dones_t = torch.tensor(dones, dtype=torch.float32, device=device)

    q_values = policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        # Double DQN: policy picks the best action, target evaluates it
        best_actions = policy_net(next_states_t).argmax(dim=1)
        next_q_values = target_net(next_states_t).gather(1, best_actions.unsqueeze(1)).squeeze(1)
        targets = rewards_t + GAMMA * next_q_values * (1.0 - dones_t)

    loss = nn.functional.huber_loss(q_values, targets)

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
    optimizer.step()

    return loss.item()


def save_model(policy_net, save_dir, step):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"step{step}.pt")
    torch.save(policy_net.state_dict(), path)
    print(f"  Model saved to {path}")
    return path


def run_training(save_dir, on_checkpoint=None):
    """Run the full training loop.

    Args:
        save_dir: Directory to save model checkpoints.
        on_checkpoint: Optional callback called after each checkpoint save
                       (e.g. vol.commit for Modal volumes).
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    env = make_vectorized_env(num_envs=NUM_ENVS)
    n_actions = env.single_action_space.n
    print(f"Action space: {n_actions} actions")
    print(f"Parallel envs: {NUM_ENVS}")

    policy_net = DQN(n_actions).to(device)
    target_net = DQN(n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(BUFFER_SIZE)

    os.makedirs(save_dir, exist_ok=True)

    obs, _ = env.reset()
    episode_rewards = np.zeros(NUM_ENVS)
    episode_count = 0
    recent_rewards = []
    global_step = 0

    print(f"Saving to: {save_dir}")
    print(f"Total steps: {TOTAL_STEPS:,}")
    print()

    start_time = time.time()

    while global_step < TOTAL_STEPS:
        epsilon = compute_epsilon(global_step)
        actions = select_actions(obs, policy_net, epsilon, n_actions, device)

        next_obs, rewards, terminateds, truncateds, infos = env.step(actions)
        dones = np.logical_or(terminateds, truncateds)

        for i in range(NUM_ENVS):
            replay_buffer.push(obs[i], actions[i], rewards[i], next_obs[i], dones[i])
            episode_rewards[i] += rewards[i]

            if dones[i]:
                episode_count += 1
                recent_rewards.append(episode_rewards[i])
                if episode_count % LOG_FREQ == 0:
                    now = time.time()
                    elapsed = now - start_time
                    sps = global_step / elapsed if elapsed > 0 else 0
                    avg_reward = np.mean(recent_rewards[-100:])
                    remaining = (TOTAL_STEPS - global_step) / sps if sps > 0 else 0
                    print(
                        f"Episode {episode_count:>5d} | "
                        f"Step {global_step:>8,d} | "
                        f"Reward {episode_rewards[i]:>6.1f} | "
                        f"Avg(100) {avg_reward:>6.1f} | "
                        f"Epsilon {epsilon:.3f} | "
                        f"SPS {sps:>6.0f} | "
                        f"ETA {remaining/60:>5.1f}m"
                    )
                episode_rewards[i] = 0.0

        obs = next_obs
        global_step += NUM_ENVS

        # Train once we have enough experience
        if len(replay_buffer) >= MIN_BUFFER_SIZE:
            train_step(policy_net, target_net, replay_buffer, optimizer, device)

        # Update target network
        if global_step % TARGET_UPDATE_FREQ < NUM_ENVS:
            target_net.load_state_dict(policy_net.state_dict())

        # Save checkpoint
        if global_step % SAVE_FREQ < NUM_ENVS:
            save_model(policy_net, save_dir, global_step)
            if on_checkpoint:
                on_checkpoint()

    # Save final model
    final_path = save_model(policy_net, save_dir, global_step)
    if on_checkpoint:
        on_checkpoint()
    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time/60:.1f}m ({total_time:.0f}s)")
    print(f"Avg SPS: {TOTAL_STEPS / total_time:.0f}")
    print(f"Final model: {final_path}")

    env.close()
    return final_path


def main():
    run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir = os.path.join(os.path.dirname(__file__), "saved_models", run_name)
    run_training(save_dir)


if __name__ == "__main__":
    main()
