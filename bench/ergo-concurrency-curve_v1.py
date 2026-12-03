#!/usr/bin/env python3
"""ergo-concurrency-curve_v1.py — Measure C1, C2, C4, C8, C12 concurrency scaling and post-burst C1 recovery on Ergo.

Evaluates:
  - C1 / C2 single- and dual-stream decode speed
  - C4 / C8 multi-stream aggregate & per-stream throughput
  - C12 peak burst + immediate post-burst C1 recovery verification.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPTS = [
    "Write a 400-word essay about the history of the printing press and its effect on literacy in Europe.",
    "Write a 400-word essay about how the Silk Road shaped trade between China and the Mediterranean.",
    "Write a 400-word essay about the invention of the steam engine and the first factories.",
    "Write a 400-word essay about the history of cartography from Ptolemy to satellite maps.",
    "Write a 400-word essay about how railways changed time zones and daily life in the 19th century.",
    "Write a 400-word essay about the development of vaccines from Jenner to modern mRNA.",
    "Write a 400-word essay about the history of the bicycle and its role in women's mobility.",
    "Write a 400-word essay about the origins of the postal service and long-distance letters.",
    "Write a 400-word essay about the evolution of lighthouses and maritime navigation.",
    "Write a 400-word essay about how the telegraph transformed international journalism.",
    "Write a 400-word essay about the history of public libraries from Alexandria to the modern era.",
    "Write a 400-word essay about the development of mechanical clocks and urban timekeeping.",
]


def call_stream(base: str, prompt: str, max_tokens: int = 256, timeout: int = 900) -> dict:
    body = {
        "model": "ergo",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                delta = ch.get("delta", {})
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    now = time.time()
                    first = first or now
                    last = now
    ct = usage.get("completion_tokens", 0)
    stream_tps = ct / (last - first) if first and last and last > first and ct > 1 else 0.0
    return {
        "t0": t0,
        "first": first,
        "last": last,
        "ttft_s": round(first - t0, 3) if first else None,
        "completion_tokens": ct,
        "stream_decode_tps": round(stream_tps, 2),
    }


def run_wave(base: str, conc: int, max_tokens: int) -> dict:
    out: list[dict | None] = [None] * conc

    def worker(i: int) -> None:
        try:
            out[i] = call_stream(base, PROMPTS[i % len(PROMPTS)], max_tokens=max_tokens)
        except Exception as exc:
            out[i] = {"error": repr(exc)}

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ok = [o for o in out if o and "error" not in o and o["first"] and o["last"]]
    tot_tok = sum(o["completion_tokens"] for o in ok)
    wall_s = max(o["last"] for o in ok) - min(o["t0"] for o in ok) if ok else 0.0
    agg_tps = tot_tok / wall_s if wall_s > 0 else 0.0
    per_stream_med = statistics.median(o["stream_decode_tps"] for o in ok) if ok else 0.0
    ttft_med = statistics.median(o["ttft_s"] for o in ok) if ok else 0.0
    ttft_max = max(o["ttft_s"] for o in ok) if ok else 0.0
    return {
        "concurrency": conc,
        "ok": len(ok),
        "total_tokens": tot_tok,
        "wall_s": round(wall_s, 2),
        "aggregate_tps": round(agg_tps, 2),
        "per_stream_median_tps": round(per_stream_med, 2),
        "ttft_median_s": round(ttft_med, 3),
        "ttft_max_s": round(ttft_max, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18051")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Warmup 1 request (discarded)
    call_stream(args.base, PROMPTS[0], max_tokens=64)

    waves = []
    for conc, mt in ((1, 512), (2, 384), (4, 320), (8, 256), (12, 256)):
        row = run_wave(args.base, conc, mt)
        print(json.dumps(row), flush=True)
        waves.append(row)

    # Immediate post-burst C1 recovery check
    rec = run_wave(args.base, 1, 512)
    rec["phase"] = "post_c12_recovery_c1"
    print(json.dumps(rec), flush=True)

    result = {"tag": args.tag, "waves": waves, "recovery_c1": rec}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
