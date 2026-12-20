import modal

app = modal.App("gpu-check")


# Cost limits: keep usage inside Modal's free monthly credits.
@app.function(
    gpu="T4",
    max_containers=1,  # never scale past one GPU
    timeout=120,  # seconds; stops a stuck call (default 300)
    scaledown_window=10,  # seconds; idle GPU time is billed (default 60)
)
def check():
    import subprocess

    return subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout


@app.local_entrypoint()
def main():
    print(check.remote())
