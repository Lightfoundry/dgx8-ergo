#!/usr/bin/env python3
"""ergo-spec-probe_v1.py — Measure decode tok/s and DSpark accepted tokens/step + step latency via /metrics deltas.
Usage: --base http://127.0.0.1:18051 [--tag t] ; runs prose 512 tok x2, code 1024 tok x1, prose+thinking 1x."""
import argparse, json, time, urllib.request, re
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--tag", default=""); a = ap.parse_args()
def met():
    t = urllib.request.urlopen(a.base + "/metrics", timeout=20).read().decode()
    g = lambda n: sum(float(x) for x in re.findall(r"^vllm:" + n + r"\{[^}]*\} ([0-9.e+]+)$", t, re.M))
    pos = {int(p): float(v) for p, v in re.findall(r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"\} ([0-9.e+]+)$', t, re.M)}
    return g("spec_decode_num_drafts_total"), g("spec_decode_num_accepted_tokens_total"), pos
def call(prompt, mt, think):
    body = {"model": "ergo", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": think}}
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); first = last = None; u = {}
    for line in urllib.request.urlopen(req, timeout=1800):
        if not line.startswith(b"data: {"): continue
        c = json.loads(line[6:]); u = c.get("usage") or u
        for ch in c.get("choices", []):
            d = ch.get("delta", {})
            if (d.get("content") or "") + (d.get("reasoning") or "") + (d.get("reasoning_content") or ""):
                now = time.time(); first = first or now; last = now
    return u["completion_tokens"], last - first
P = "Write a 400-word essay about the history of the printing press and its effect on literacy in Europe."
for name, prompt, mt, th in (("prose", P, 512, False), ("prose", P.replace("printing press", "steam engine"), 512, False), ("code", "implement the tetris game. output HTML code directly - no explanation.", 1024, False), ("prose+think", P.replace("printing press", "bicycle"), 700, True)):
    d0, a0, p0 = met(); n, sec = call(prompt, mt, th); d1, a1, p1 = met(); steps = d1 - d0
    out = {"tag": a.tag, "kind": name, "tokens": n, "tps": round(n / sec, 2)}
    if steps: out.update(steps=int(steps), tok_per_step=round(n / steps, 2), step_ms=round(sec / steps * 1000, 1), acc_by_pos=[round((p1.get(i, 0) - p0.get(i, 0)) / steps, 2) for i in sorted(p1)])
    else: out.update(step_ms=round(sec / n * 1000, 1))
    print(json.dumps(out), flush=True)
