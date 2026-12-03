#!/usr/bin/env python3
"""ergo-r11-precheck_v1.py — Standalone SM121a hardware and real-weight precheck (HotRep-32-v2 builder & LM head quantization check).

1. Compares HotRep-32 (32x 2-way) vs HotRep-32-3way (8x 3-way + 16x 2-way) + rank-swap refinement on real 7.4K-tok Ergo trace,
   and exports logical-256 compatible expert_hotrep_32_v2.pt (preserving E=256 power-of-two router!).
2. Measures real-weight Ergo shared_up_proj/shared_down_proj & lm_head (output.weight) fidelity (cos, rel_l2, top1 match)
   and SM121a M=6 latency across BF16, fp8_per_channel, and nvfp4_weight_only.
3. Validates OnlineQuantizationConfig targets pattern matching on Ergo layer names.
"""
from __future__ import annotations

import glob
import json
import random
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open


def find_shard(model_dir: str, tensor_name: str) -> str:
    idx_path = f"{model_dir}/model.safetensors.index.json"
    with open(idx_path) as f:
        wm = json.load(f)["weight_map"]
    return f"{model_dir}/{wm[tensor_name]}"


def eval_hotrep_configs(freq: torch.Tensor) -> dict:
    """freq: [63, 256] int64 real routing counts."""
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    # Pre-draw [63, 600, 48] and [63, 600, 32] empirical token-expert selections on GPU
    draws_m6 = torch.empty((63, 600, 48), dtype=torch.int64, device=dev)
    draws_m4 = torch.empty((63, 600, 32), dtype=torch.int64, device=dev)
    for l_idx in range(63):
        p = (freq[l_idx].float().to(dev) + 1.0)
        p = p / p.sum()
        draws_m6[l_idx] = torch.multinomial(p.expand(600, 256), 48, replacement=True)
        draws_m4[l_idx] = torch.multinomial(p.expand(600, 256), 32, replacement=True)

    def build_and_sim(n_3way: int, n_2way: int, do_swap: bool):
        assert 2 * n_3way + n_2way == 32
        n_phys = 288
        per_rank = 36
        p2l_all = torch.zeros((64, n_phys), dtype=torch.int64)
        isp_all = torch.zeros((64, n_phys), dtype=torch.bool)
        log2prim_all = torch.zeros((64, 256), dtype=torch.int32)
        hot_prim_all = torch.full((64, n_3way + n_2way), -1, dtype=torch.int32)
        hot_alt1_all = torch.full((64, n_3way + n_2way), -1, dtype=torch.int32)
        hot_alt2_all = torch.full((64, n_3way + n_2way), -1, dtype=torch.int32)

        tot_m6 = 0.0
        tot_m4 = 0.0

        for l_idx in range(63):
            lid = l_idx + 1
            counts = freq[l_idx].tolist()
            order = sorted(range(256), key=lambda e: counts[e], reverse=True)
            hot3 = order[:n_3way]
            hot2 = order[n_3way : n_3way + n_2way]
            hot_set3 = set(hot3)
            hot_set2 = set(hot2)

            # Effective per-copy expected load for greedy initial placement
            eff = [
                counts[e] / (3.0 if e in hot_set3 else (2.0 if e in hot_set2 else 1.0))
                for e in range(256)
            ]

            buckets: list[list[tuple[int, int]]] = [[] for _ in range(8)]  # (logical_e, copy_id 0/1/2)
            loads = [0.0] * 8

            # Place hot3 (3 distinct ranks) and hot2 (2 distinct ranks) FIRST, then cold primaries!
            for e in hot3:
                r_picks = sorted((rk for rk in range(8) if len(buckets[rk]) < per_rank), key=lambda rk: (loads[rk], len(buckets[rk])))[:3]
                for c_id, rk in enumerate(r_picks):
                    buckets[rk].append((e, c_id))
                    loads[rk] += eff[e]
            for e in hot2:
                r_picks = sorted((rk for rk in range(8) if len(buckets[rk]) < per_rank), key=lambda rk: (loads[rk], len(buckets[rk])))[:2]
                for c_id, rk in enumerate(r_picks):
                    buckets[rk].append((e, c_id))
                    loads[rk] += eff[e]
            for e in order:
                if e in hot_set3 or e in hot_set2:
                    continue
                rk = min((r for r in range(8) if len(buckets[r]) < per_rank), key=lambda r: (loads[r], len(buckets[r])))
                buckets[rk].append((e, 0))
                loads[rk] += eff[e]

            if do_swap:
                # Local swap search among cold primaries (copy==0 and not in hot3/hot2) to minimize variance of cold base load
                rng = random.Random(1000 + lid)
                cold_pos = [
                    (rk, idx)
                    for rk in range(8)
                    for idx, (e, c) in enumerate(buckets[rk])
                    if c == 0 and e not in hot_set3 and e not in hot_set2
                ]
                # Pre-evaluate on 200 M=6 draws on CPU/GPU? Fast GPU eval!
                d_sub = draws_m6[l_idx, :250]  # [250, 48]

                def eval_buckets(bkts):
                    l2p = [0] * 256
                    hp_l, ha1_l, ha2_l = [], [], []
                    slot_of = {}
                    for rk in range(8):
                        for s_i, (e, c) in enumerate(bkts[rk]):
                            ps = rk * per_rank + s_i
                            slot_of[(e, c)] = ps
                            if c == 0:
                                l2p[e] = ps
                    for e in hot3:
                        hp_l.append(slot_of[(e, 0)])
                        ha1_l.append(slot_of[(e, 1)])
                        ha2_l.append(slot_of[(e, 2)])
                    for e in hot2:
                        hp_l.append(slot_of[(e, 0)])
                        ha1_l.append(slot_of[(e, 1)])
                        ha2_l.append(slot_of[(e, 1)])
                    l2p_t = torch.tensor(l2p, device=dev, dtype=torch.int64)
                    mapped = l2p_t[d_sub]  # [250, 48]
                    pres = torch.zeros((250, n_phys), device=dev, dtype=torch.int32)
                    pres.scatter_(1, mapped, 1)
                    rl = pres.view(250, 8, per_rank).sum(dim=-1)  # [250, 8]
                    for idx_h in range(len(hp_l)):
                        ps, a1, a2 = hp_l[idx_h], ha1_l[idx_h], ha2_l[idx_h]
                        act = pres[:, ps] > 0
                        r0, r1, r2 = ps // per_rank, a1 // per_rank, a2 // per_rank
                        l0, l1, l2 = rl[:, r0], rl[:, r1], rl[:, r2]
                        # Pick min load among (r0, r1, r2)
                        best_is_1 = act & (l1 < l0) & (l1 <= l2)
                        best_is_2 = act & (a2 != a1) & (l2 < l0) & (l2 < l1)
                        rl[:, r0] -= (best_is_1 | best_is_2).int()
                        rl[:, r1] += best_is_1.int()
                        rl[:, r2] += best_is_2.int()
                    return rl.amax(dim=-1).float().mean().item()

                best_score = eval_buckets(buckets)
                for _ in range(120):
                    (ra, ia), (rb, ib) = rng.sample(cold_pos, 2)
                    if ra == rb:
                        continue
                    buckets[ra][ia], buckets[rb][ib] = buckets[rb][ib], buckets[ra][ia]
                    sc = eval_buckets(buckets)
                    if sc < best_score - 1e-4:
                        best_score = sc
                    else:
                        buckets[ra][ia], buckets[rb][ib] = buckets[rb][ib], buckets[ra][ia]

            # Finalize layer tables
            slot_of = {}
            for rk in range(8):
                # Sort within rank so primary comes first for clean determinism
                buckets[rk].sort(key=lambda pair: (pair[1], pair[0]))
                for s_i, (e, c) in enumerate(buckets[rk]):
                    ps = rk * per_rank + s_i
                    p2l_all[lid, ps] = e
                    isp_all[lid, ps] = (c == 0)
                    slot_of[(e, c)] = ps
                    if c == 0:
                        log2prim_all[lid, e] = ps

            hp_l, ha1_l, ha2_l = [], [], []
            for e in hot3:
                hp_l.append(slot_of[(e, 0)])
                ha1_l.append(slot_of[(e, 1)])
                ha2_l.append(slot_of[(e, 2)])
            for e in hot2:
                hp_l.append(slot_of[(e, 0)])
                ha1_l.append(slot_of[(e, 1)])
                ha2_l.append(slot_of[(e, 1)])

            hot_prim_all[lid] = torch.tensor(hp_l, dtype=torch.int32)
            hot_alt1_all[lid] = torch.tensor(ha1_l, dtype=torch.int32)
            hot_alt2_all[lid] = torch.tensor(ha2_l, dtype=torch.int32)

            # Full 600-draw evaluation (2-pass coalesced 3-way)
            l2p_t = log2prim_all[lid].long().to(dev)
            for tag_m, dr in (("M6", draws_m6[l_idx]), ("M4", draws_m4[l_idx])):
                mapped = l2p_t[dr]
                pres = torch.zeros((600, n_phys), device=dev, dtype=torch.int32)
                pres.scatter_(1, mapped, 1)
                rl = pres.view(600, 8, per_rank).sum(dim=-1)
                choice = torch.zeros((600, len(hp_l)), device=dev, dtype=torch.int32)  # 0=p, 1=a1, 2=a2
                for idx_h in range(len(hp_l)):
                    ps, a1, a2 = hp_l[idx_h], ha1_l[idx_h], ha2_l[idx_h]
                    act = pres[:, ps] > 0
                    r0, r1, r2 = ps // per_rank, a1 // per_rank, a2 // per_rank
                    l0, l1, l2 = rl[:, r0], rl[:, r1], rl[:, r2]
                    c1 = act & (l1 < l0) & ((a2 == a1) | (l1 <= l2))
                    c2 = act & (a2 != a1) & (l2 < l0) & (l2 < l1)
                    rl[:, r0] -= (c1 | c2).int()
                    rl[:, r1] += c1.int()
                    rl[:, r2] += c2.int()
                    choice[:, idx_h] = torch.where(c2, 2, torch.where(c1, 1, 0))
                # Pass 2 strict refinement (diff >= 2)
                for idx_h in range(len(hp_l)):
                    ps, a1, a2 = hp_l[idx_h], ha1_l[idx_h], ha2_l[idx_h]
                    act = pres[:, ps] > 0
                    r0, r1, r2 = ps // per_rank, a1 // per_rank, a2 // per_rank
                    cur_c = choice[:, idx_h]
                    cur_r = torch.where(cur_c == 2, r2, torch.where(cur_c == 1, r1, r0))
                    cur_l = rl.gather(1, cur_r.unsqueeze(1)).squeeze(1)
                    l0, l1, l2 = rl[:, r0], rl[:, r1], rl[:, r2]
                    l2_eff = l2 if a2 != a1 else torch.full_like(l2, 9999)
                    min_l = torch.minimum(l0, torch.minimum(l1, l2_eff))
                    move = act & (cur_l >= min_l + 2)
                    if move.any():
                        new_c = torch.where(l0 == min_l, 0, torch.where(l1 == min_l, 1, 2))
                        new_c = torch.where(move, new_c, cur_c)
                        new_r = torch.where(new_c == 2, r2, torch.where(new_c == 1, r1, r0))
                        rl.scatter_add_(1, cur_r.long().unsqueeze(1), (-move.to(rl.dtype)).unsqueeze(1))
                        rl.scatter_add_(1, new_r.long().unsqueeze(1), move.to(rl.dtype).unsqueeze(1))
                        choice[:, idx_h] = new_c
                w = rl.amax(dim=-1).float().mean().item()
                if tag_m == "M6":
                    tot_m6 += w
                else:
                    tot_m4 += w

        payload = {
            "n_physical": n_phys,
            "n_redundant": 32,
            "per_rank": per_rank,
            "n_3way": n_3way,
            "n_2way": n_2way,
            "phys_to_logical": p2l_all,
            "is_primary": isp_all,
            "logical_to_prim": log2prim_all,
            "hot_prim": hot_prim_all,
            "hot_alt": hot_alt1_all,
            "hot_alt2": hot_alt2_all,
        }
        return round(tot_m6, 2), round(tot_m4, 2), payload

    results = {}
    best_key = None
    best_m6 = 1e9
    best_payload = None
    for name, n3, n2, sw in (
        ("32x2way_greedy", 0, 32, False),
        ("8x3way_16x2way_greedy", 8, 16, False),
        ("6x3way_20x2way_greedy", 6, 20, False),
        ("8x3way_16x2way_swap", 8, 16, True),
        ("4x3way_24x2way_swap", 4, 24, True),
        ("0x3way_32x2way_swap", 0, 32, True),
    ):
        m6, m4, pl = build_and_sim(n3, n2, sw)
        results[name] = {"worst_rank_uniq_M6": m6, "worst_rank_uniq_M4": m4}
        print(f"[HotRep sim] {name}: M6={m6} M4={m4}", flush=True)
        if m4 + m6 < best_m6:
            best_m6 = m4 + m6
            best_key = name
            best_payload = pl

    out_pt = "/var/tmp/ergo-patches/live/expert_hotrep_32_v2.pt"
    torch.save(best_payload, out_pt)
    results["winner"] = best_key
    results["saved_pt"] = out_pt
    return results


def eval_shared_and_lm_head(model_dir: str) -> dict:
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig, _find_matching_targets
    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod
    from vllm.model_executor.layers.quantization.online.nvfp4 import Nvfp4WeightOnlyOnlineLinearMethod

    dev = torch.device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)

    # 1. Validate OnlineQuantizationConfig targets matching
    targets = {
        "*.attention.*": "fp8_per_channel",
        "*.up": "fp8_per_channel",
        "*.down": "fp8_per_channel",
        "*.shared_*": "nvfp4_weight_only",
    }
    qargs = QuantizationConfigArgs(targets=targets)
    qcfg = OnlineQuantizationConfig(qargs)
    sample_names = [
        "model.layers.0.attention.wqkv",
        "model.layers.0.attention.wo",
        "model.layers.0.feed_forward.up",
        "model.layers.0.feed_forward.down",
        "model.layers.1.feed_forward.shared_up_proj",
        "model.layers.1.feed_forward.shared_down_proj",
        "lm_head",
    ]
    matches = {n: _find_matching_targets(n, qcfg.args.targets) for n in sample_names}
    print("[Targets check]", matches, flush=True)

    # 2. Load real Layer 1 shared_up_proj [8192, 8192] & shared_down_proj [8192, 8192] TP=8 shard ([1024, 8192] / [8192, 1024])
    sh1 = find_shard(model_dir, "layers.1.feed_forward.shared_up_proj")
    with safe_open(sh1, framework="pt", device="cpu") as f:
        w_up = f.get_tensor("layers.1.feed_forward.shared_up_proj")[:, :1024].t().contiguous().to(dev, dtype=torch.bfloat16)  # [1024, 8192]
    sh2 = find_shard(model_dir, "layers.1.feed_forward.shared_down_proj")
    with safe_open(sh2, framework="pt", device="cpu") as f:
        w_dn = f.get_tensor("layers.1.feed_forward.shared_down_proj")[:1024, :].t().contiguous().to(dev, dtype=torch.bfloat16)  # [8192, 1024]

    x = torch.randn((6, 8192), device=dev, dtype=torch.bfloat16) * 0.5
    ref_up = F.linear(x, w_up)
    ref_act = F.relu(ref_up.float()).square().to(torch.bfloat16)
    ref_shared = F.linear(ref_act, w_dn)

    def bench_method(method_cls, w_a: torch.Tensor, w_b: torch.Tensor, n_layers: int):
        class Dummy(torch.nn.Module):
            tp_size = 1
            params_dtype = torch.bfloat16

        la, lb = Dummy(), Dummy()
        ma, mb = method_cls(), method_cls()
        ma.create_weights(la, w_a.shape[1], [w_a.shape[0]], w_a.shape[1], w_a.shape[0], torch.bfloat16)
        mb.create_weights(lb, w_b.shape[1], [w_b.shape[0]], w_b.shape[1], w_b.shape[0], torch.bfloat16)
        la, lb = la.to_empty(device=dev), lb.to_empty(device=dev)
        la.weight.data.copy_(w_a)
        lb.weight.data.copy_(w_b)
        ma.process_weights_after_loading(la)
        mb.process_weights_after_loading(lb)

        def fwd():
            u = ma.apply(la, x)
            a = F.relu(u.float()).square().to(torch.bfloat16)
            return mb.apply(lb, a)

        out = fwd()
        cos = F.cosine_similarity(out.flatten().float(), ref_shared.flatten().float(), dim=0).item()
        rel = (out.float() - ref_shared.float()).norm().item() / ref_shared.float().norm().item()

        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for _ in range(5):
                fwd()
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            for _ in range(n_layers):
                fwd()
        for _ in range(20):
            cg.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            cg.replay()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 200
        return {"cos": round(cos, 6), "rel_l2": round(rel, 5), f"ms_{n_layers}L_M6": round(ms, 3)}

    shared_res = {
        "fp8_per_channel": bench_method(Fp8PtpcOnlineLinearMethod, w_up, w_dn, 63),
        "nvfp4_weight_only": bench_method(Nvfp4WeightOnlyOnlineLinearMethod, w_up, w_dn, 63),
    }
    del w_up, w_dn
    torch.cuda.empty_cache()

    # 3. Load real output.weight (lm_head) TP=8 shard [32768, 8192]
    sh_out = find_shard(model_dir, "output.weight")
    with safe_open(sh_out, framework="pt", device="cpu") as f:
        w_head = f.get_tensor("output.weight")[:32768, :].contiguous().to(dev, dtype=torch.bfloat16)

    h = F.rms_norm(torch.randn((6, 8192), device=dev, dtype=torch.float32), (8192,), None, 1e-6).to(torch.bfloat16)
    ref_logits = F.linear(h, w_head)

    # Benchmark BF16 vs FP8 vs NVFP4 lm_head
    def bench_head(method_cls):
        if method_cls is None:
            fn = lambda: F.linear(h, w_head)
            out = fn()
        else:
            class DummyH(torch.nn.Module):
                tp_size = 1
                params_dtype = torch.bfloat16
            lh = DummyH()
            mh = method_cls()
            mh.create_weights(lh, w_head.shape[1], [w_head.shape[0]], w_head.shape[1], w_head.shape[0], torch.bfloat16)
            lh = lh.to_empty(device=dev)
            lh.weight.data.copy_(w_head)
            mh.process_weights_after_loading(lh)
            fn = lambda: mh.apply(lh, h)
            out = fn()
        cos = F.cosine_similarity(out.flatten().float(), ref_logits.flatten().float(), dim=0).item()
        rel = (out.float() - ref_logits.float()).norm().item() / ref_logits.float().norm().item()
        top1_eq = (out.argmax(dim=-1) == ref_logits.argmax(dim=-1)).float().mean().item()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 200
        return {"cos": round(cos, 6), "rel_l2": round(rel, 5), "top1_match": round(top1_eq, 4), "ms_M6": round(ms, 3)}

    head_res = {
        "bf16": bench_head(None),
        "fp8_per_channel": bench_head(Fp8PtpcOnlineLinearMethod),
        "nvfp4_weight_only": bench_head(Nvfp4WeightOnlyOnlineLinearMethod),
    }
    return {"targets_matches": matches, "shared_63L": shared_res, "lm_head_M6": head_res}


def main() -> None:
    hists = torch.load("/var/tmp/ergo-patches/live/expert_freq_raw.pt", map_location="cpu")
    n_passes = len(hists) // 63
    freq = torch.zeros((63, 256), dtype=torch.int64)
    for p in range(n_passes):
        for l_idx in range(63):
            freq[l_idx] += hists[p * 63 + l_idx].long()

    hotrep_res = eval_hotrep_configs(freq)
    quant_res = eval_shared_and_lm_head("/var/tmp/models/Ergo")
    out = {"hotrep": hotrep_res, "quant": quant_res}
    print("FINAL_PRECHECK_JSON")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
