import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from breakout.env import make_vectorized_env
from models.actor_critic import ActorCritic

# --- Hyperparameters ---
TOTAL_STEPS = 5_000_000
N_STEPS = 128          # steps per env per rollout
N_ENVS = 8
BATCH_SIZE = N_STEPS * N_ENVS  # 1024
N_EPOCHS = 4           # PPO epochs per rollout
MINIBATCH_SIZE = 256
GAMMA = 0.99
GAE_LAMBDA = 0.95      # GAE lambda for advantage estimation
CLIP_EPSILON = 0.2     # PPO clipping parameter
LEARNING_RATE = 2.5e-4
ENTROPY_COEF = 0.01    # Entropy bonus coefficient
VALUE_COEF = 0.5       # Value loss coefficient
MAX_GRAD_NORM = 0.5
LOG_FREQ = 10
SAVE_FREQ = 500_000


def save_model(model, save_dir, step):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"step{step}.pt")
    torch.save(model.state_dict(), path)
    print(f"  Model saved to {path}")
    return path


def run_training(save_dir, on_checkpoint=None):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    env = make_vectorized_env(num_envs=N_ENVS)
    n_actions = env.single_action_space.n
    print(f"Action space: {n_actions} actions")
    print(f"Parallel envs: {N_ENVS}")

    model = ActorCritic(n_actions).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-5)

    os.makedirs(save_dir, exist_ok=True)

    obs, _ = env.reset()
    obs_shape = obs.shape[1:]
    episode_rewards = np.zeros(N_ENVS)
    episode_count = 0
    recent_rewards = []
    global_step = 0
    num_updates = TOTAL_STEPS // BATCH_SIZE

    print(f"Saving to: {save_dir}")
    print(f"Total steps: {TOTAL_STEPS:,}")
    print(f"Updates: {num_updates}, batch size: {BATCH_SIZE}")
    print()

    start_time = time.time()

    for update in range(1, num_updates + 1):
        # Learning rate annealing
        frac = 1.0 - (update - 1) / num_updates
        lr = frac * LEARNING_RATE
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # --- Collect rollout ---
        rollout_obs = np.zeros((N_STEPS, N_ENVS, *obs_shape), dtype=np.uint8)
        rollout_actions = np.zeros((N_STEPS, N_ENVS), dtype=np.int32)
        rollout_log_probs = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)
        rollout_rewards = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)
        rollout_dones = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)
        rollout_values = np.zeros((N_STEPS, N_ENVS), dtype=np.float32)

        for step in range(N_STEPS):
            global_step += N_ENVS
            rollout_obs[step] = obs

            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.uint8, device=device)
                dist, value = model(obs_t)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            rollout_actions[step] = action.cpu().numpy()
            rollout_log_probs[step] = log_prob.cpu().numpy()
            rollout_values[step] = value.cpu().numpy()

            next_obs, rewards, terminateds, truncateds, infos = env.step(rollout_actions[step])
            dones = np.logical_or(terminateds, truncateds)
            rollout_rewards[step] = np.clip(rewards, -1.0, 1.0)
            rollout_dones[step] = dones

            for i in range(N_ENVS):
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
                            f"SPS {sps:>6.0f} | "
                            f"ETA {remaining/60:>5.1f}m"
                        )
                    episode_rewards[i] = 0.0

            obs = next_obs

        # Bootstrap value for last step
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.uint8, device=device)
            _, next_value = model(obs_t)
            next_value = next_value.cpu().numpy()

        # --- Compute GAE ---
        advantages = np.zeros_like(rollout_rewards)
        last_gae = np.zeros(N_ENVS)
        for t in reversed(range(N_STEPS)):
            if t == N_STEPS - 1:
                next_val = next_value
            else:
                next_val = rollout_values[t + 1]
            next_non_terminal = 1.0 - rollout_dones[t]
            delta = rollout_rewards[t] + GAMMA * next_val * next_non_terminal - rollout_values[t]
            advantages[t] = last_gae = delta + GAMMA * GAE_LAMBDA * next_non_terminal * last_gae

        returns = advantages + rollout_values

        # Flatten batch: (N_STEPS, N_ENVS, ...) -> (BATCH_SIZE, ...)
        b_obs = rollout_obs.reshape(-1, *obs_shape)
        b_actions = rollout_actions.reshape(-1)
        b_log_probs = rollout_log_probs.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        # Normalize advantages
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # --- PPO update ---
        b_inds = np.arange(BATCH_SIZE)
        for epoch in range(N_EPOCHS):
            np.random.shuffle(b_inds)
            for start in range(0, BATCH_SIZE, MINIBATCH_SIZE):
                end = start + MINIBATCH_SIZE
                mb_inds = b_inds[start:end]

                mb_obs = torch.tensor(b_obs[mb_inds], dtype=torch.uint8, device=device)
                mb_actions = torch.tensor(b_actions[mb_inds], dtype=torch.long, device=device)
                mb_old_log_probs = torch.tensor(b_log_probs[mb_inds], dtype=torch.float32, device=device)
                mb_advantages = torch.tensor(b_advantages[mb_inds], dtype=torch.float32, device=device)
                mb_returns = torch.tensor(b_returns[mb_inds], dtype=torch.float32, device=device)

                dist, values = model(mb_obs)
                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy()

                # Clipped surrogate objective
                ratio = (new_log_probs - mb_old_log_probs).exp()
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(values, mb_returns)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                loss = policy_loss + VALUE_COEF * value_loss + ENTROPY_COEF * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        # Save checkpoint
        if global_step % SAVE_FREQ < BATCH_SIZE:
            save_model(model, save_dir, global_step)
            if on_checkpoint:
                on_checkpoint()

    # Save final model
    final_path = save_model(model, save_dir, global_step)
    if on_checkpoint:
        on_checkpoint()
    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time/60:.1f}m ({total_time:.0f}s)")
    print(f"Avg SPS: {TOTAL_STEPS / total_time:.0f}")
    print(f"Final model: {final_path}")

    env.close()
    return final_path


def main():
    run_name = f"ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models", run_name)
    run_training(save_dir)


if __name__ == "__main__":
    main()
