"""Three ways to cold-start the same vLLM server on Modal.

  Download  fetch weights from Hugging Face on every start (baseline)
  Cached    read weights from a Modal Volume
  Snapshot  restore an already-initialized server from a GPU memory snapshot (alpha)

Setup:    modal run vllm_cold_start.py::download_weights
          modal deploy vllm_cold_start.py     (snapshots need a deployed app)
Measure:  python benchmark.py

The sleep-mode + snapshot pattern follows Modal's vllm_low_latency.py example.
"""

import json
import os
import subprocess
import time

import modal

APP_NAME = "vllm-cold-start"
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PORT = 8000
CACHE = "/cache"

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("vllm-cold-start-weights", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .uv_pip_install("vllm==0.11.2", "huggingface-hub==0.36.0")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TORCH_CPP_LOG_LEVEL": "FATAL",
            "VLLM_SERVER_DEV_MODE": "1",  # enables /sleep and /wake_up (localhost only)
        }
    )
)

with image.imports():
    import requests

# Same hardware and cost limits for every variant, so the comparison is fair.
GPU_CONFIG = dict(
    image=image,
    gpu="A10",
    cpu=4,
    memory=16384,
    max_containers=1,  # never more than one GPU per variant
    single_use_containers=True,  # one request per container: every call is cold
    startup_timeout=600,  # seconds; stops a stuck start
    timeout=120,  # seconds; stops a stuck request
)


def start_vllm(**env: str) -> subprocess.Popen:
    """Launch vLLM and block until it is healthy. Flags are identical for all variants."""
    process = subprocess.Popen(
        ["vllm", "serve", MODEL, "--revision", REVISION, "--served-model-name", MODEL,
         "--host", "127.0.0.1", "--port", str(PORT), "--max-model-len", "4096",
         "--gpu-memory-utilization", "0.8", "--enable-sleep-mode",
         "--uvicorn-log-level", "error"],
        env={**os.environ, **env},
    )
    while True:  # bounded by startup_timeout
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {process.returncode}")
        try:
            requests.get(f"http://127.0.0.1:{PORT}/health", timeout=5).raise_for_status()
            return process
        except requests.exceptions.RequestException:
            time.sleep(0.25)


def post(path: str, **kwargs):
    response = requests.post(f"http://127.0.0.1:{PORT}{path}", timeout=100, **kwargs)
    response.raise_for_status()
    return response


def stream_chat(prompt: str, max_tokens: int):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for line in post("/v1/chat/completions", json=body, stream=True).iter_lines():
        if line.startswith(b"data: ") and line != b"data: [DONE]":
            choices = json.loads(line[6:])["choices"]
            if choices and (text := choices[0]["delta"].get("content")):
                yield text


def respond(server, prompt: str, max_tokens: int):
    """Yield text chunks, then one dict describing how this container started."""
    yield from stream_chat(prompt, max_tokens)
    yield {
        "container": os.environ.get("MODAL_TASK_ID"),
        "init_s": round(server.init_s, 2),
        "snapshot_taken_at": getattr(server, "snapshot_taken_at", None),
    }


@app.function(image=image, volumes={CACHE: weights}, timeout=900)
def download_weights():
    """One-time setup on CPU, so no GPU time is spent downloading."""
    from huggingface_hub import snapshot_download

    print(snapshot_download(MODEL, revision=REVISION, cache_dir=CACHE))
    weights.commit()


@app.cls(**GPU_CONFIG)
class Download:
    @modal.enter()
    def start(self):
        t = time.monotonic()
        self.process = start_vllm(HF_HUB_CACHE="/tmp/hf")
        self.init_s = time.monotonic() - t

    @modal.method()
    def chat(self, prompt: str, max_tokens: int = 64):
        yield from respond(self, prompt, max_tokens)

    @modal.exit()
    def stop(self):
        self.process.terminate()


@app.cls(**GPU_CONFIG, volumes={CACHE: weights})
class Cached:
    @modal.enter()
    def start(self):
        t = time.monotonic()
        self.process = start_vllm(HF_HUB_CACHE=CACHE, HF_HUB_OFFLINE="1")
        self.init_s = time.monotonic() - t

    @modal.method()
    def chat(self, prompt: str, max_tokens: int = 64):
        yield from respond(self, prompt, max_tokens)

    @modal.exit()
    def stop(self):
        self.process.terminate()


@app.cls(
    **GPU_CONFIG,
    volumes={CACHE: weights},
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class Snapshot:
    @modal.enter(snap=True)
    def start(self):
        """Runs once, before the snapshot: start, warm up, then drop the KV cache."""
        self.process = start_vllm(HF_HUB_CACHE=CACHE, HF_HUB_OFFLINE="1")
        for _ in range(3):
            list(stream_chat("Hello!", 16))
        post("/sleep?level=1")
        self.snapshot_taken_at = time.time()

    @modal.enter(snap=False)
    def restore(self):
        """Runs on every start, after the snapshot is restored."""
        t = time.monotonic()
        post("/wake_up")
        self.init_s = time.monotonic() - t

    @modal.method()
    def chat(self, prompt: str, max_tokens: int = 64):
        yield from respond(self, prompt, max_tokens)

    @modal.exit()
    def stop(self):
        self.process.terminate()
