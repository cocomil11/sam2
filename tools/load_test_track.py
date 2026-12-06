#!/usr/bin/env python3
"""
Load test for tools/sam_mobile_server.py: /initialize once, then send /track at a
fixed rate without waiting for responses (same as the VisTranslator app), and
report latency per frame_index.

Usage (server already running on the GPU machine):

    # 1) bf16 (default)
    python tools/sam_mobile_server.py --port 8080 2>&1 | tee server_bf16.log
    python tools/load_test_track.py --duration 120 --csv bf16.csv

    # 2) fp32
    python tools/sam_mobile_server.py --port 8080 --no-autocast 2>&1 | tee server_fp32.log
    python tools/load_test_track.py --duration 120 --csv fp32.csv

    # Summarise server-side timings (infer_ms / lock_wait_ms) from the server log
    python tools/load_test_track.py --summarize-log server_bf16.log
    python tools/load_test_track.py --summarize-log server_fp32.log
"""

import argparse
import base64
import csv
import re
import statistics
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import cv2
import numpy as np
import requests


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://localhost:8080")
    p.add_argument("--video", default="demo/data/gallery/05_default_juggle.mp4",
                   help="Video whose frames are sent (looped).")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Initial bbox in pixels of the resized frame (default: centre quarter).")
    p.add_argument("--width", type=int, default=1920, help="Frame width sent (default 1920, Vision Pro).")
    p.add_argument("--height", type=int, default=1080, help="Frame height sent (default 1080).")
    p.add_argument("--jpeg-quality", type=int, default=85)
    p.add_argument("--hz", type=float, default=2.0, help="Send rate (default 2 Hz).")
    p.add_argument("--duration", type=float, default=120.0, help="Seconds to send /track.")
    p.add_argument("--timeout", type=float, default=30.0, help="Per-request timeout (app uses 30 s).")
    p.add_argument("--include-masks", action="store_true")
    p.add_argument("--wait", action="store_true",
                   help="Wait for each response before sending the next (instead of fire-and-forget).")
    p.add_argument("--csv", help="Write per-request results to this CSV.")
    p.add_argument("--bucket", type=int, default=20, help="frame_index bucket size for the summary.")
    p.add_argument("--summarize-log", metavar="SERVER_LOG",
                   help="Only summarise METRICS lines from a server log, then exit.")
    return p.parse_args()


def load_frames(path: str, width: int, height: int, quality: int, max_frames: int = 300) -> List[str]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {path}")
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (width, height))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        frames.append(base64.b64encode(buf.tobytes()).decode("ascii"))
    cap.release()
    if not frames:
        sys.exit(f"No frames read from {path}")
    return frames


def pct(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def print_bucket_table(rows: List[Dict], key: str, bucket: int, title: str) -> None:
    """rows: dicts with 'frame_index' and `key`. Prints median/p95 per bucket."""
    print(f"\n{title}")
    print(f"{'frame_index':>14} {'n':>5} {'median':>9} {'p95':>9} {'max':>9}")
    groups: Dict[int, List[float]] = {}
    for r in rows:
        if r.get("frame_index") is None or r.get(key) is None:
            continue
        groups.setdefault((r["frame_index"] - 1) // bucket, []).append(r[key])
    for b in sorted(groups):
        v = groups[b]
        lo, hi = b * bucket + 1, (b + 1) * bucket
        print(f"{lo:>6}-{hi:<7} {len(v):>5} {statistics.median(v):>9.1f} {pct(v, 0.95):>9.1f} {max(v):>9.1f}")


METRICS_RE = re.compile(r"METRICS (.*)$")


def summarize_log(path: str, bucket: int) -> None:
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            mm = METRICS_RE.search(line)
            if not mm:
                continue
            kv = dict(tok.split("=", 1) for tok in mm.group(1).split() if "=" in tok)
            if kv.get("endpoint") != "track":
                continue
            row = {"status": int(kv["status"])}
            for k in ("frame_index", "waiters"):
                row[k] = int(kv[k]) if kv.get(k, "-") != "-" else None
            for k in ("decode_ms", "lock_wait_ms", "infer_ms", "total_ms", "cuda_mem_mb"):
                row[k] = float(kv[k]) if kv.get(k, "-") != "-" else None
            rows.append(row)
    if not rows:
        sys.exit(f"No METRICS track lines in {path}")
    ok = [r for r in rows if r["status"] == 200]
    print(f"{path}: {len(rows)} /track requests, {len(ok)} OK, "
          f"status counts: { {s: sum(1 for r in rows if r['status'] == s) for s in sorted({r['status'] for r in rows})} }")
    print_bucket_table(ok, "infer_ms", bucket, "Server inference time (ms) per frame_index")
    print_bucket_table(ok, "lock_wait_ms", bucket, "Server lock wait (ms) per frame_index")
    print_bucket_table(ok, "total_ms", bucket, "Server total time (ms) per frame_index")
    mem = [r["cuda_mem_mb"] for r in ok if r["cuda_mem_mb"] is not None]
    waiters = [r["waiters"] for r in ok if r["waiters"] is not None]
    if mem:
        print(f"\ncuda_mem_mb: first={mem[0]:.1f} last={mem[-1]:.1f} max={max(mem):.1f}")
    if waiters:
        print(f"waiters: max={max(waiters)} last={waiters[-1]}")


def main() -> None:
    args = parse_args()
    if args.summarize_log:
        summarize_log(args.summarize_log, args.bucket)
        return

    frames = load_frames(args.video, args.width, args.height, args.jpeg_quality)
    print(f"Loaded {len(frames)} frames, ~{len(frames[0]) / 1024:.0f} KB base64 each")

    session = requests.Session()
    health = session.get(f"{args.server}/health", timeout=10).json()
    print(f"/health: {health}")

    bbox = args.bbox or [args.width * 0.375, args.height * 0.375, args.width * 0.625, args.height * 0.625]
    session_id = f"loadtest-{uuid.uuid4()}"
    t0 = time.perf_counter()
    r = session.post(f"{args.server}/initialize", json={
        "session_id": session_id, "image": frames[0], "bounding_boxes": [bbox],
        "object_ids": [1], "include_masks": args.include_masks,
    }, timeout=args.timeout)
    print(f"/initialize: HTTP {r.status_code} in {(time.perf_counter() - t0) * 1000:.0f} ms -> "
          f"bboxes={r.json().get('bounding_boxes')}")
    r.raise_for_status()

    results = []
    lock = threading.Lock()

    def send(seq: int, sent_at: float) -> None:
        payload = {"session_id": session_id, "image": frames[seq % len(frames)],
                   "include_masks": args.include_masks}
        row = {"seq": seq, "sent_s": sent_at - start, "status": None, "frame_index": None,
               "latency_ms": None, "error": ""}
        t = time.perf_counter()
        try:
            # one connection per request, like concurrent URLSession tasks
            resp = requests.post(f"{args.server}/track", json=payload, timeout=args.timeout)
            row["status"] = resp.status_code
            if resp.ok:
                row["frame_index"] = resp.json().get("frame_index")
        except requests.RequestException as e:
            row["error"] = type(e).__name__
        row["latency_ms"] = (time.perf_counter() - t) * 1000
        with lock:
            results.append(row)

    interval = 1.0 / args.hz
    start = time.perf_counter()
    seq = 0
    with ThreadPoolExecutor(max_workers=256) as pool:
        while time.perf_counter() - start < args.duration:
            next_at = start + seq * interval
            delay = next_at - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            if args.wait:
                send(seq, time.perf_counter())
            else:
                pool.submit(send, seq, time.perf_counter())
            seq += 1
            if seq % 20 == 0:
                with lock:
                    done = len(results)
                print(f"  sent={seq} answered={done} in_flight={seq - done}", flush=True)
        print("Waiting for in-flight requests...")

    results.sort(key=lambda r: r["seq"])
    ok = [r for r in results if r["status"] == 200]
    errors: Dict[str, int] = {}
    for r in results:
        if r["status"] != 200:
            k = r["error"] or f"HTTP {r['status']}"
            errors[k] = errors.get(k, 0) + 1
    print(f"\nSent {len(results)} /track over {args.duration:.0f} s at {args.hz} Hz "
          f"({'wait' if args.wait else 'fire-and-forget'}); OK {len(ok)}; errors {errors or 'none'}")

    # Client latency vs send order (frame_index is assigned in processing order on the server)
    rows = [{"frame_index": r["seq"] + 1, "latency_ms": r["latency_ms"]} for r in ok]
    print_bucket_table(rows, "latency_ms", args.bucket, "Client round-trip latency (ms) by send order")

    out_of_order = sum(1 for a, b in zip(ok, ok[1:]) if b["frame_index"] < a["frame_index"])
    print(f"\nResponses whose frame_index is lower than the previously sent frame's: {out_of_order}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
