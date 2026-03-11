# Atari Breakout DQN

Train a Double DQN agent to play Atari Breakout using PyTorch and Gymnasium.

## Setup

```bash
uv sync
```

## Training

### Local

```bash
uv run python -m breakout.train
```

Checkpoints are saved to `breakout/saved_models/run_<timestamp>/`.

### Modal (cloud GPU)

```bash
uv run modal run breakout/train_modal.py
```

Runs on a T4 GPU via [Modal](https://modal.com). Checkpoints are saved to the `atari-saved-models` Modal Volume. Download them with:

```bash
modal volume get atari-saved-models <path>
```

Both entry points share the same training loop in `breakout/train.py`.

## Evaluation

```bash
uv run python -m breakout.eval --model breakout/saved_models/run_XXX/stepN.pt
```

Options:
- `--episodes N` — number of episodes to run (default: 5)
- `--no-render` — disable rendering

## Project structure

```
breakout/
  train.py          # Training loop (shared by local and Modal)
  train_modal.py    # Modal wrapper (cloud GPU entry point)
  env.py            # Gymnasium environment setup
  eval.py           # Evaluate a trained model
  saved_models/     # Local checkpoints
models/
  dqn.py            # DQN network and replay buffer
```
