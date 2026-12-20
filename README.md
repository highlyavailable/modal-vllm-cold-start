# vLLM cold starts on Modal

How long does a request wait when no server is running? This measures the time from
sending a request to receiving the first token, for the same vLLM server started three ways.

| Variant | What happens on each start | Median | Range | Runs |
|---|---|---|---|---|
| `Download` | Fetch weights from Hugging Face, start vLLM | 102.7 s | 99.7–106.2 s | 5 |
| `Cached` | Read weights from a Modal Volume, start vLLM | 87.0 s | 86.7–87.3 s | 5 |
| `Snapshot` | Restore a running server from a GPU memory snapshot | 5.0 s | 4.5–6.3 s | 5 |

Measured 2026-12-20 with Qwen3-1.7B, vLLM 0.11.2 and one A10 GPU. No runs failed.
Every run is in [results.jsonl](results.jsonl).

## What it shows

Caching the weights saves about 16 seconds, close to the 13–15 seconds vLLM reports for
the download. Most of the remaining time is vLLM getting ready: its logs show about
20 seconds loading the model (only about 1 second of that reading weights) and about
33 seconds initializing the engine, of which about 25 is `torch.compile`.
A snapshot is taken after that work is done, so a restored server skips it.

## What it doesn't show

- **One small model on one GPU type.** Larger models have more state to restore. Modal's
  docs say snapshots don't help when reading weights dominates the startup time.
- **`Cached` could be faster.** It doesn't cache vLLM's compiled artifacts or use
  `--enforce-eager`. Both are good things to try next.
- **The first start is not free.** Creating the snapshot took about 97 seconds in one test,
  and Modal may create several. Starts that create a snapshot are left out of the table.
- **GPU availability is separate.** An earlier attempt on an L4 queued for about 9 minutes
  waiting for capacity. The benchmark runs on the A10 did not hit a queue like that.
- **Five runs from one laptop**, all within about 20 minutes. GPU snapshots are an alpha feature.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install modal && modal setup
modal run vllm_cold_start.py::download_weights   # once, CPU only
modal deploy vllm_cold_start.py                  # snapshots need a deployed app
python benchmark.py --runs 5                     # about 20 minutes
```

Building and measuring this used under $1 of Modal credit. Each variant is limited to one
GPU container, containers exit after one request, and there is no public endpoint.
To remove the app: `modal app stop vllm-cold-start`.

## Files

- `vllm_cold_start.py`: the Modal app, with the three variants
- `benchmark.py`: sends the requests and prints the table
- `gpu_check.py`: a minimal check that prints `nvidia-smi` from a T4

The snapshot pattern (vLLM sleep mode plus a GPU snapshot) follows Modal's
[`vllm_low_latency.py`](https://github.com/modal-labs/modal-examples/blob/main/05_inference/llm-serving/vllm_low_latency.py)
example. Built with help from Claude Code.
