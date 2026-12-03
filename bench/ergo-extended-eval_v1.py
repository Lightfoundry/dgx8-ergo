#!/usr/bin/env python3
"""ergo-extended-eval_v1.py — Post-1M recovery, Korean C1 prose, and stochastic (temp=0.6, temp=1.0) DSpark block-rejection benchmark.

Verifies:
  1. Immediate single-stream Prose C1 speed right after 1,004,215-token (>1M) prefill (no memory fragmentation / slowdown).
  2. Korean 4-essay single-stream C1 decode throughput (thinking=False, temperature=0).
  3. Stochastic sampling (temperature=0.6 and temperature=1.0) single-stream C1 throughput & acceptance rate
     (live verification of our Triton-fused `_sample_sequential_topk` murmur3 Gumbel-max + vLLM block rejection).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request

KO_PROSE = [
    "인쇄술의 발명이 근대 유럽과 조선의 지식 보급 및 문해율에 미친 영향을 비교하여 공백 포함 1200자 내외의 논설문으로 작성하라.",
    "실크로드 해상·육상 교역망이 동서양의 기술, 의학, 화폐 제도에 미친 변화를 구체적 사례와 함께 상세히 서술하라.",
    "증기기관과 철도의 보급이 19세기 표준시 제정, 도시화, 물류 혁신에 미친 영향을 체계적으로 설명하라.",
    "제너의 종두법부터 현대 mRNA 백신에 이르기까지 예방의학의 발전 과정을 과학사적 관점에서 상세히 서술하라.",
]

EN_PROSE = [
    "Write a 400-word essay about the history of the printing press and its effect on literacy in Europe.",
    "Write a 400-word essay about how the Silk Road shaped trade between China and the Mediterranean.",
    "Write a 400-word essay about the invention of the steam engine and the first factories.",
    "Write a 400-word essay about the development of vaccines from Jenner to modern mRNA.",
]


def get_metrics(base: str):
    t = urllib.request.urlopen(base + "/metrics", timeout=20).read().decode()
    d = sum(float(x) for x in re.findall(r"^vllm:spec_decode_num_drafts_total\{[^}]*\} ([0-9.e+]+)$", t, re.M))
    pos = {
        int(p): float(v)
        for p, v in re.findall(
            r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"\} ([0-9.e+]+)$',
            t,
            re.M,
        )
    }
    return d, pos


def call_one(base: str, prompt: str, temperature: float = 0.0, max_tokens: int = 512) -> dict:
    body = {
        "model": "ergo",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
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
    text = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            if not line.startswith(b"data: {"):
                continue
            c = json.loads(line[6:])
            if c.get("usage"):
                usage = c["usage"]
            for ch in c.get("choices", []):
                delta = ch.get("delta", {})
                s = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if s:
                    now = time.time()
                    first = first or now
                    last = now
                    text.append(s)
    ct = usage.get("completion_tokens", 0)
    dec_s = (last - first) if (first and last and last > first) else 0.0
    tps = ct / dec_s if dec_s > 0 and ct > 1 else 0.0
    return {
        "completion_tokens": ct,
        "ttft_s": round(first - t0, 3) if first else None,
        "decode_s": round(dec_s, 3),
        "decode_tps": round(tps, 2),
        "sample_head": "".join(text)[:120],
    }


def eval_suite(base: str, name: str, prompts: list[str], temperature: float) -> dict:
    d0, p0 = get_metrics(base)
    runs = [call_one(base, pr, temperature=temperature, max_tokens=512) for pr in prompts]
    d1, p1 = get_metrics(base)
    steps = max(d1 - d0, 1.0)
    tps_list = [r["decode_tps"] for r in runs]
    tot_tok = sum(r["completion_tokens"] for r in runs)
    tot_s = sum(r["decode_s"] for r in runs)
    acc = [round((p1.get(i, 0.0) - p0.get(i, 0.0)) / steps, 3) for i in sorted(p1)]
    row = {
        "suite": name,
        "temperature": temperature,
        "median_tps": round(statistics.median(tps_list), 2),
        "mean_tps": round(statistics.mean(tps_list), 2),
        "min_tps": min(tps_list),
        "max_tps": max(tps_list),
        "steps": int(steps),
        "tok_per_step": round(tot_tok / steps, 2),
        "step_ms": round(tot_s / steps * 1000.0, 1),
        "acc_by_pos": acc,
        "runs": runs,
    }
    print(json.dumps({k: v for k, v in row.items() if k != "runs"}, ensure_ascii=False), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18051")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = {
        "tag": args.tag,
        "post_1m_en_temp0": eval_suite(args.base, "post_1m_en_temp0", EN_PROSE[:2], 0.0),
        "korean_prose4_temp0": eval_suite(args.base, "korean_prose4_temp0", KO_PROSE, 0.0),
        "en_prose4_temp06": eval_suite(args.base, "en_prose4_temp06", EN_PROSE, 0.6),
        "en_prose4_temp10": eval_suite(args.base, "en_prose4_temp10", EN_PROSE, 1.0),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
