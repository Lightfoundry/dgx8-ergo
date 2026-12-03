#!/usr/bin/env python3
"""gr8-ds41-bench_v1.py — Standard OpenAI-compatible decode, concurrency, and prefill benchmark.
Runs prose C1 x3, code (Tetris) C1 x3, prose C8 x2, and ~171K cold prefill x1 (--long). Streaming, temperature=0, thinking=False.
Decode tok/s = completion_tokens / (last_chunk - first_token); C8 aggregate = sum(completion_tokens) / wall_time.
Usage: --base http://127.0.0.1:18051 --model ergo --tag r22 --out x.json [--long] [--quick]"""
import argparse, json, time, urllib.request, threading, statistics

PROSE = ["Write a 400-word essay about the history of the printing press and its effect on literacy in Europe.",
         "Write a 400-word essay about how the Silk Road shaped trade between China and the Mediterranean.",
         "Write a 400-word essay about the invention of the steam engine and the first factories.",
         "Write a 400-word essay about the history of cartography from Ptolemy to satellite maps.",
         "Write a 400-word essay about how railways changed time zones and daily life in the 19th century.",
         "Write a 400-word essay about the development of vaccines from Jenner to modern mRNA.",
         "Write a 400-word essay about the history of the bicycle and its role in women's mobility.",
         "Write a 400-word essay about the origins of the postal service and long-distance letters."]
CODE = "implement the tetris game. output HTML code directly - no explanation."

def call(base, model, prompt, max_tokens, timeout=1800):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; usage = {}; chars = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            c = json.loads(line[6:])
            if c.get("usage"):
                usage = c["usage"]
            for ch in c.get("choices", []):
                d = ch.get("delta", {})
                t = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if t:
                    now = time.time(); first = first or now; last = now; chars += len(t)
    ct = usage.get("completion_tokens", 0); pt = usage.get("prompt_tokens", 0)
    dec = ct / (last - first) if first and last and last > first and ct > 1 else None
    return {"t0": t0, "first": first, "last": last, "ttft": (first - t0) if first else None, "completion_tokens": ct,
            "prompt_tokens": pt, "decode_tps": round(dec, 2) if dec else None, "chars": chars}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--model", default="ergo")
    ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True); ap.add_argument("--long", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Smoke test: 1 prose request (64 tokens)")
    a = ap.parse_args(); res = {"tag": a.tag, "base": a.base, "model": a.model, "started": time.strftime("%F %T")}
    if a.quick:
        res["quick"] = call(a.base, a.model, PROSE[0], 64); print(json.dumps(res["quick"])); json.dump(res, open(a.out, "w"), indent=1); return
    call(a.base, a.model, PROSE[1], 64)  # Warmup (discarded)
    res["prose_c1"] = [call(a.base, a.model, PROSE[0], 512) for _ in range(3)]
    res["code_c1"] = [call(a.base, a.model, CODE, 4096) for _ in range(3)]
    res["prose_c8"] = []
    for _ in range(2):
        out = [None] * 8
        def w(i):
            try: out[i] = call(a.base, a.model, PROSE[i], 256)
            except Exception as e: out[i] = {"error": repr(e)}
        th = [threading.Thread(target=w, args=(i,)) for i in range(8)]; [t.start() for t in th]; [t.join() for t in th]
        ok = [o for o in out if o and "error" not in o and o["first"]]
        agg = sum(o["completion_tokens"] for o in ok) / (max(o["last"] for o in ok) - min(o["t0"] for o in ok)) if len(ok) == 8 else None
        res["prose_c8"].append({"streams": out, "ok": len(ok), "aggregate_tps": round(agg, 2) if agg else None,
                                "per_stream_median": statistics.median([o["decode_tps"] for o in ok if o["decode_tps"]]) if ok else None})
    if a.long:
        para = " ".join(f"Line {i}: the ledger shows item {i * 7 % 1000} shipped to depot {i % 37} on day {i % 365}." for i in range(1, 6300))
        r = call(a.base, a.model, para + "\n\nHow many depots are mentioned? Answer with one number.", 16)
        r["prefill_tps"] = round(r["prompt_tokens"] / r["ttft"], 1) if r.get("ttft") and r["prompt_tokens"] else None
        res["prefill_long"] = r
    med = lambda xs: statistics.median([x for x in xs if x is not None]) if any(x is not None for x in xs) else None
    res["summary"] = {"prose_c1_tps": med([r["decode_tps"] for r in res["prose_c1"]]),
                      "code_c1_tps": med([r["decode_tps"] for r in res["code_c1"]]),
                      "prose_c8_aggregate_tps": med([r["aggregate_tps"] for r in res["prose_c8"]]),
                      "prefill_long": {k: res.get("prefill_long", {}).get(k) for k in ("prompt_tokens", "ttft", "prefill_tps")} if a.long else None}
    res["finished"] = time.strftime("%F %T"); json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res["summary"]))

if __name__ == "__main__":
    main()
