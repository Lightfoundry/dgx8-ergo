#!/usr/bin/env python3
"""ergo-correctness_v1.py — Ergo serving sanity check: Korean QA, tool calling, thinking-off control, and 105K-token needle recall. Usage: --base http://127.0.0.1:18051 --out f.json"""
import argparse, json, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--model", default="ergo"); ap.add_argument("--out", required=True); a = ap.parse_args()
def c(body, t=900):
    body["model"] = a.model; s = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=t))
    return r, round(time.time() - s, 2)
res = {}
r, d = c({"messages": [{"role": "user", "content": "대한민국의 수도는 어디이고, 그 도시를 흐르는 강의 이름은 무엇인가? 두 문장으로 답하라."}], "max_tokens": 400, "temperature": 0})
res["korean"] = {"content": r["choices"][0]["message"]["content"], "usage": r["usage"], "sec": d}
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]
r, d = c({"messages": [{"role": "user", "content": "What's the weather in Hanoi in celsius? Use the tool."}], "tools": tools, "max_tokens": 400, "temperature": 0})
res["tool"] = {"tool_calls": r["choices"][0]["message"].get("tool_calls"), "finish": r["choices"][0]["finish_reason"], "sec": d}
r, d = c({"messages": [{"role": "user", "content": "Reply with exactly: OK"}], "max_tokens": 50, "temperature": 0, "chat_template_kwargs": {"thinking": False}})
res["nothink"] = {"content": r["choices"][0]["message"]["content"], "reasoning": r["choices"][0]["message"].get("reasoning"), "usage": r["usage"], "sec": d}
para = " ".join(f"Line {i}: item {i*7%1000} shipped to depot {i%37} on day {i%365}." for i in range(1, 2200))
r, d = c({"messages": [{"role": "user", "content": para + "\n\nThe secret code is PLUM-4471.\n\n" + para + "\n\nWhat is the secret code? Answer with the code only."}], "max_tokens": 300, "temperature": 0})
res["long"] = {"content": r["choices"][0]["message"]["content"], "usage": r["usage"], "sec": d}
json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
for k, v in res.items(): print(k, json.dumps(v, ensure_ascii=False)[:420])
