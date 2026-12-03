#!/usr/bin/env python3
"""ergo-prose8-bench_v1.py — 8-topic single-stream (C1) prose decode benchmark.

Runs all 8 standard 400-word essay prompts sequentially at C1 (512 max_tokens, temperature=0, thinking=False)
to prevent single-prompt overfitting, reporting per-prompt tps, median, mean, min, max, and exact step_ms / tok_per_step.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request

PROSE = [
    "Write a 400-word essay about the history of the printing press and its effect on literacy in Europe.",
    "Write a 400-word essay about how the Silk Road shaped trade between China and the Mediterranean.",
    "Write a 400-word essay about the invention of the steam engine and the first factories.",
    "Write a 400-word essay about the history of cartography from Ptolemy to satellite maps.",
    "Write a 400-word essay about how railways changed time zones and daily life in the 19th century.",
    "Write a 400-word essay about the development of vaccines from Jenner to modern mRNA.",
    "Write a 400-word essay about the history of the bicycle and its role in women's mobility.",
    "Write a 400-word essay about the origins of the postal service and long-distance letters.",
]


def get_drafts(base: str) -> float:
    t = urllib.request.urlopen(base + "/metrics", timeout=20).read().decode()
    return sum(float(x) for x in re.findall(r"^vllm:spec_decode_num_drafts_total\{[^}]*\} ([0-9.e+]+)$", t, re.M))


def call_one(base: str, prompt: str, max_tokens: int = 512) -> dict:
    body = {
        "model": "ergo",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    usage = {}
    for line in urllib.request.urlopen(req, timeout=1800):
        if not line.startswith(b"data: {"):
            continue
        c = json.loads(line[6:])
        if c.get("usage"):
            usage = c["usage"]
        for ch in c.get("choices", []):
            d = ch.get("delta", {})
            if (d.get("content") or "") + (d.get("reasoning_content") or ""):
                now = time.time()
                first = first or now
                last = now
    ct = usage.get("completion_tokens", 0)
    dur = (last - first) if (first and last and last > first) else 1e-6
    return {
        "prompt": prompt[:48],
        "completion_tokens": ct,
        "ttft_s": round(first - t0, 3) if first else None,
        "decode_s": round(dur, 3),
        "decode_tps": round(ct / dur, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18051")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Warmup
    call_one(args.base, "Write two sentences about oceans.", 64)

    d0 = get_drafts(args.base)
    runs = []
    for p in PROSE:
        r = call_one(args.base, p, 512)
        runs.append(r)
        print(json.dumps(r), flush=True)
    d1 = get_drafts(args.base)

    tps_list = [r["decode_tps"] for r in runs]
    tot_tok = sum(r["completion_tokens"] for r in runs)
    tot_sec = sum(r["decode_s"] for r in runs)
    steps = max(d1 - d0, 1.0)

    summary = {
        "tag": args.tag,
        "median_tps": round(statistics.median(tps_list), 2),
        "mean_tps": round(statistics.mean(tps_list), 2),
        "weighted_tps": round(tot_tok / tot_sec, 2),
        "min_tps": min(tps_list),
        "max_tps": max(tps_list),
        "steps": int(steps),
        "tok_per_step": round(tot_tok / steps, 2),
        "step_ms": round(tot_sec / steps * 1000, 1),
        "runs": runs,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    main()
