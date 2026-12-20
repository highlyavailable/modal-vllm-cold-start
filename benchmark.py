"""Measure request-to-first-token time for cold starts of the deployed app.

Usage: python benchmark.py [--runs 5]

Runs one request at a time, rotating through the variants. Every run is appended
to results.jsonl, including failures and runs that had to create a snapshot.
"""

import argparse
import json
import statistics
import time
from datetime import datetime, timezone

import modal

from vllm_cold_start import APP_NAME

VARIANTS = ["Download", "Cached", "Snapshot"]
PROMPT = "In one sentence, what is a GPU cold start?"


def cold_request(variant: str) -> dict:
    server = modal.Cls.from_name(APP_NAME, variant)()
    row = {"variant": variant, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    sent_at, t0 = time.time(), time.monotonic()
    text, info = "", {}
    try:
        for chunk in server.chat.remote_gen(PROMPT):
            if isinstance(chunk, dict):
                info = chunk
            else:
                row.setdefault("first_token_s", round(time.monotonic() - t0, 2))
                text += chunk
    except Exception as e:
        return {**row, "error": f"{type(e).__name__}: {e}"[:300]}
    taken_at = info.pop("snapshot_taken_at", None)
    # A snapshot newer than our request was created by this very start.
    return {**row, **info, "created_snapshot": bool(taken_at and taken_at > sent_at), "text": text}


def record(row: dict, phase: str) -> dict:
    row["phase"] = phase
    with open("results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print({k: v for k, v in row.items() if k != "text"}, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    runs = parser.parse_args().runs

    # Snapshots are created on the first few starts; do that before measuring.
    for _ in range(4):
        row = record(cold_request("Snapshot"), "prepare")
        if "error" not in row and not row["created_snapshot"]:
            break

    rows = [record(cold_request(v), "measure") for _ in range(runs) for v in VARIANTS]

    ok = [r for r in rows if "error" not in r]
    containers = [r["container"] for r in ok]
    assert len(set(containers)) == len(containers), "a container was reused: not a cold start"

    print(f"\n{'variant':<10}{'runs':>5}{'median':>9}{'min':>8}{'max':>8}  (seconds to first token)")
    for v in VARIANTS:
        times = [r["first_token_s"] for r in ok if r["variant"] == v and not r["created_snapshot"]]
        if times:
            print(f"{v:<10}{len(times):>5}{statistics.median(times):>9.1f}{min(times):>8.1f}{max(times):>8.1f}")
    excluded = len(rows) - len(ok), sum(r["created_snapshot"] for r in ok)
    print(f"Not in the table: {excluded[0]} failed, {excluded[1]} that created a snapshot")


if __name__ == "__main__":
    main()
