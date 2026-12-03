#!/usr/bin/env python3
"""ergo-prefill-ctx_v1.py — Cold prefill throughput and long-context needle recall benchmark.
Generates N synthetic lines (~23.8 tokens/line) with a unique per-run seed to bypass prefix caching, embeds a random needle code at the midpoint, and measures prompt_tokens / TTFT (streaming, temperature=0, thinking=False).
Usage: --base http://127.0.0.1:18051 --lines 1340 5300 20900 --out f.json [--tag t]"""
import argparse, json, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--lines", type=int, nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--tag", default=""); a = ap.parse_args(); res = []
for n in a.lines:
    seed = int(time.time()) % 100000; code = f"PLUM-{seed % 9000 + 1000}"; half = n // 2
    mk = lambda lo, hi: " ".join(f"Line {i}: item {(i * 7 + seed) % 1000} shipped to depot {i % 37} on day {i % 365}." for i in range(lo, hi))
    prompt = f"Run {seed}. " + mk(1, half) + f"\n\nThe secret code is {code}.\n\n" + mk(half, n) + "\n\nWhat is the secret code? Answer with the code only."
    body = {"model": "ergo", "messages": [{"role": "user", "content": prompt}], "max_tokens": 24, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False}}
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); t0 = time.time(); first = None; text = ""; u = {}
    try:
        for line in urllib.request.urlopen(req, timeout=7200):
            if not line.startswith(b"data: {"): continue
            c = json.loads(line[6:]); u = c.get("usage") or u
            for ch in c.get("choices", []):
                t = ch.get("delta", {}).get("content") or ""
                if t: first = first or time.time(); text += t
        r = {"tag": a.tag, "lines": n, "prompt_tokens": u.get("prompt_tokens"), "ttft_s": round(first - t0, 2), "prefill_tps": round(u["prompt_tokens"] / (first - t0), 1), "answer": text.strip(), "expected": code, "ok": code in text}
    except Exception as e:
        r = {"tag": a.tag, "lines": n, "error": repr(e)[:300], "sec": round(time.time() - t0, 1)}
    res.append(r); print(json.dumps(r), flush=True); json.dump(res, open(a.out, "w"), indent=1)
