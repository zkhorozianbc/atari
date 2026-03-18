import modal

app = modal.App("atari-breakout-dqn")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")  # OpenCV deps
    .uv_pip_install(
        "torch>=2.0",
        "gymnasium[atari]>=1.2.3",
        "ale-py>=0.10.2",
        "numpy>=1.24",
        "opencv-python>=4.8",
    )
    .add_local_dir("models", remote_path="/root/models")
    .add_local_dir("breakout", remote_path="/root/breakout")
)

vol = modal.Volume.from_name("atari-saved-models", create_if_missing=True)


@app.function(image=image, gpu="T4", timeout=10800, volumes={"/results": vol})
def train():
    import sys

    sys.path.insert(0, "/root")

    from datetime import datetime

    from breakout.train import run_training

    run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return run_training(save_dir=f"/results/{run_name}", on_checkpoint=vol.commit)


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\nDone! Model saved to Modal Volume 'atari-saved-models' at: {result}")
    print("Download with: modal volume get atari-saved-models <filename>")
