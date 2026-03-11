import argparse

import torch

from breakout.env import make_env
from models.dqn import DQN


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN on Breakout")
    parser.add_argument(
        "--model", type=str, required=True, help="Path to a saved .pt model file"
    )
    parser.add_argument(
        "--episodes", type=int, default=5, help="Number of episodes to run"
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable rendering (useful for benchmarking)",
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    render_mode = None if args.no_render else "human"
    env = make_env(render_mode=render_mode)
    n_actions = env.action_space.n

    model = DQN(n_actions).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded model from {args.model}")
    print(f"Device: {device}")
    print()

    total_reward = 0.0
    for ep in range(1, args.episodes + 1):
        state, _ = env.reset()
        episode_reward = 0.0
        steps = 0

        while True:
            with torch.no_grad():
                state_t = torch.tensor(
                    state, dtype=torch.uint8, device=device
                ).unsqueeze(0)
                action = model(state_t).argmax(dim=1).item()

            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1

            if terminated or truncated:
                break

        print(f"Episode {ep}: reward = {episode_reward:.1f}, steps = {steps}")
        total_reward += episode_reward

    avg = total_reward / args.episodes
    print(f"\nAverage reward over {args.episodes} episodes: {avg:.1f}")

    env.close()


if __name__ == "__main__":
    main()
