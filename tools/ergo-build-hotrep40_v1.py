#!/usr/bin/env python3
"""ergo-build-hotrep40_v1.py — Build and verify HotRep-40-v2 (n_phys=296, per_rank=37, n_red=40) on SM121a.

1. Sweeps hybrid 3-way + 2-way allocations (2*n_3way + n_2way == 40) + 200-step swap refinement on real 7.4K-tok Ergo routing trace.
2. Verifies HummingLayer(num_experts=37) MXFP4xMXFP8 grouped GEMM executes cleanly on SM121a GPU.
3. Saves winning table to /var/tmp/ergo-patches/live/expert_hotrep_40_v2.pt.
"""
from __future__ import annotations

import json
import random
import torch
import humming
from humming import dtypes as hdt
from humming.layer import HummingLayer


def verify_humming_37(dev: torch.device) -> bool:
    wc = {"dtype": "float4e2m1", "scale_dtype": "float8e8m0", "group_size": 32}
    ic = {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32}
    l13 = HummingLayer(shape_n=4096, shape_k=8192, weight_config=wc, input_config=ic, num_experts=37, torch_dtype=torch.bfloat16).cuda()
    for p in l13.parameters():
        if p.dtype in (torch.bfloat16, torch.float16, torch.float32):
            p.data.normal_(0, 0.02)
        else:
            p.data.view(torch.uint8).fill_(127)
    l13.transform()
    x = torch.randn((6, 8192), dtype=torch.bfloat16, device=dev)
    offs = torch.zeros((38,), dtype=torch.int32, device=dev)
    for e in range(6):
        offs[e + 1] = e + 1
    offs[6:] = 6
    q1, s1, s1_2 = humming.ops.process_input(
        x, quant_mode=l13.humming_config.input_quant_mode, quant_dtype="float8e4m3",
        quant_group_size=32, group_scale_dtype="float8e8m0", hadamard_block_size=None,
    )
    cc = json.dumps({"gemm_type": "grouped_contiguous"})
    o13 = l13(q1, input_scale=s1, input_scale_2=s1_2, expert_layout=offs, valid_shape_m=6, compute_config=cc)
    torch.cuda.synchronize()
    assert not torch.isnan(o13[:6]).any()
    return True


def main() -> None:
    dev = torch.device("cuda:0")
    assert verify_humming_37(dev)
    print("[Humming num_experts=37 check] OK!", flush=True)

    hists = torch.load("/var/tmp/ergo-patches/live/expert_freq_raw.pt", map_location="cpu")
    n_passes = len(hists) // 63
    freq = torch.zeros((63, 256), dtype=torch.int64)
    for p in range(n_passes):
        for l_idx in range(63):
            freq[l_idx] += hists[p * 63 + l_idx].long()

    torch.manual_seed(42)
    draws_m6 = torch.empty((63, 600, 48), dtype=torch.int64, device=dev)
    draws_m4 = torch.empty((63, 600, 32), dtype=torch.int64, device=dev)
    for l_idx in range(63):
        p = freq[l_idx].float().to(dev) + 1.0
        p = p / p.sum()
        draws_m6[l_idx] = torch.multinomial(p.expand(600, 256), 48, replacement=True)
        draws_m4[l_idx] = torch.multinomial(p.expand(600, 256), 32, replacement=True)

    def build_and_sim(n_3way: int, n_2way: int, n_swap: int = 200):
        assert 2 * n_3way + n_2way == 40
        n_phys = 296
        per_rank = 37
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
            eff = [counts[e] / (3.0 if e in hot_set3 else (2.0 if e in hot_set2 else 1.0)) for e in range(256)]

            buckets: list[list[tuple[int, int]]] = [[] for _ in range(8)]
            loads = [0.0] * 8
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

            if n_swap > 0:
                rng = random.Random(2000 + lid)
                cold_pos = [
                    (rk, idx)
                    for rk in range(8)
                    for idx, (e, c) in enumerate(buckets[rk])
                    if c == 0 and e not in hot_set3 and e not in hot_set2
                ]
                d_sub = draws_m6[l_idx, :250]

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
                    mapped = l2p_t[d_sub]
                    pres = torch.zeros((250, n_phys), device=dev, dtype=torch.int32)
                    pres.scatter_(1, mapped, 1)
                    rl = pres.view(250, 8, per_rank).sum(dim=-1)
                    for idx_h in range(len(hp_l)):
                        ps, a1, a2 = hp_l[idx_h], ha1_l[idx_h], ha2_l[idx_h]
                        act = pres[:, ps] > 0
                        r0, r1, r2 = ps // per_rank, a1 // per_rank, a2 // per_rank
                        l0, l1, l2 = rl[:, r0], rl[:, r1], rl[:, r2]
                        best_is_1 = act & (l1 < l0) & ((a2 == a1) | (l1 <= l2))
                        best_is_2 = act & (a2 != a1) & (l2 < l0) & (l2 < l1)
                        rl[:, r0] -= (best_is_1 | best_is_2).to(rl.dtype)
                        rl[:, r1] += best_is_1.to(rl.dtype)
                        rl[:, r2] += best_is_2.to(rl.dtype)
                    return rl.amax(dim=-1).float().mean().item()

                best_score = eval_buckets(buckets)
                for _ in range(n_swap):
                    (ra, ia), (rb, ib) = rng.sample(cold_pos, 2)
                    if ra == rb:
                        continue
                    buckets[ra][ia], buckets[rb][ib] = buckets[rb][ib], buckets[ra][ia]
                    sc = eval_buckets(buckets)
                    if sc < best_score - 1e-4:
                        best_score = sc
                    else:
                        buckets[ra][ia], buckets[rb][ib] = buckets[rb][ib], buckets[ra][ia]

            slot_of = {}
            for rk in range(8):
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

            l2p_t = log2prim_all[lid].long().to(dev)
            for tag_m, dr in (("M6", draws_m6[l_idx]), ("M4", draws_m4[l_idx])):
                mapped = l2p_t[dr]
                pres = torch.zeros((600, n_phys), device=dev, dtype=torch.int32)
                pres.scatter_(1, mapped, 1)
                rl = pres.view(600, 8, per_rank).sum(dim=-1)
                choice = torch.zeros((600, len(hp_l)), device=dev, dtype=torch.int32)
                for idx_h in range(len(hp_l)):
                    ps, a1, a2 = hp_l[idx_h], ha1_l[idx_h], ha2_l[idx_h]
                    act = pres[:, ps] > 0
                    r0, r1, r2 = ps // per_rank, a1 // per_rank, a2 // per_rank
                    l0, l1, l2 = rl[:, r0], rl[:, r1], rl[:, r2]
                    c1 = act & (l1 < l0) & ((a2 == a1) | (l1 <= l2))
                    c2 = act & (a2 != a1) & (l2 < l0) & (l2 < l1)
                    rl[:, r0] -= (c1 | c2).to(rl.dtype)
                    rl[:, r1] += c1.to(rl.dtype)
                    rl[:, r2] += c2.to(rl.dtype)
                    choice[:, idx_h] = torch.where(c2, 2, torch.where(c1, 1, 0))
                for idx_h in range(len(hp_l)):
                    ps, a1, a2 = hp_l[idx_h], ha1_l[idx_h], ha2_l[idx_h]
                    act = pres[:, ps] > 0
                    r0, r1, r2 = ps // per_rank, a1 // per_rank, a2 // per_rank
                    cur_c = choice[:, idx_h]
                    cur_r = torch.where(cur_c == 2, r2, torch.where(cur_c == 1, r1, r0))
                    cur_l = rl.gather(1, cur_r.long().unsqueeze(1)).squeeze(1)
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
            "n_redundant": 40,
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
    best_sum = 1e9
    best_pl = None
    for name, n3, n2 in (
        ("0x3way_40x2way_swap", 0, 40),
        ("4x3way_32x2way_swap", 4, 32),
        ("6x3way_28x2way_swap", 6, 28),
        ("8x3way_24x2way_swap", 8, 24),
        ("10x3way_20x2way_swap", 10, 20),
    ):
        m6, m4, pl = build_and_sim(n3, n2, 200)
        results[name] = {"M6": m6, "M4": m4}
        print(f"[HotRep-40 sim] {name}: M6={m6} M4={m4}", flush=True)
        if m6 + m4 < best_sum:
            best_sum = m6 + m4
            best_key = name
            best_pl = pl

    out_pt = "/var/tmp/ergo-patches/live/expert_hotrep_40_v2.pt"
    torch.save(best_pl, out_pt)
    results["winner"] = best_key
    results["saved_pt"] = out_pt
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
