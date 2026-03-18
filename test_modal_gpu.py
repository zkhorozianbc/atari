import modal

app = modal.App("test-gpu")

image = modal.Image.debian_slim(python_version="3.11").uv_pip_install("torch>=2.0")


@app.function(image=image, gpu="T4")
def check_gpu():
    import torch

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
        x = torch.randn(1000, 1000, device="cuda")
        y = x @ x
        print(f"Matrix multiply on GPU: OK ({y.shape})")
    else:
        print("GPU NOT detected — torch installed without CUDA support")


@app.local_entrypoint()
def main():
    check_gpu.remote()
