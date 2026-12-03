"""verify_cap.py — Zero-overhead Triton confidence cap + 2-pass 3-way HotRep v2 router for vLLM Ergo + DSpark.

Upgrades in Wave 5 (r11):
  1. Eliminates 66 eager Python/ATen kernel launches on Rank 0 per decode step:
     - Skips DSparkMarkovHead.apply_bias_gathered wrapper completely unless ERGO_RECORD_PROB=1 or ERGO_VERIFY_ALPHA > 0.
     - Fuses all pre-AllReduce confidence stopping-rule + telemetry ops into 1 single-warp Triton kernel (`_compute_live_contrib_kernel`)
       and all post-AllReduce bit-unpack + scatter ops into 1 single-warp Triton kernel (`_unpack_and_scatter_live_kernel`).
  2. Supports HotRep v2 (`_ergo_hotrep_v2` from `expert_hotrep_32_v2.pt`):
     - Keeps E=256 power-of-two `topkGating<8, 256>` router, translating logical (0..255) -> primary physical (0..287) inside
       `_coalesced_hotrep_v2_decode_kernel` and running 2-pass 3-way coalesced min-load replica selection (`4x3-way + 24x2-way`).
     - Supports `hotrep=0` live ABAB toggle (maps logical -> primary physical without replica swapping) and `lcm(1,2,3)=6` prefill striping.
  3. Retains full backward compatibility with HotRep v1 (`_ergo_hotrep`).
"""
from __future__ import annotations

import json
import os
import time
import torch
from vllm.triton_utils import tl, triton

SPEC = os.environ.get("ERGO_VERIFY_CAP", "").strip()
ENABLED = SPEC not in ("", "0", "off", "false")
KMIN_INIT = int(os.environ.get("ERGO_VERIFY_CAP_MIN", "1"))
INIT_ALPHA = float(os.environ.get("ERGO_VERIFY_ALPHA", "0.0") or "0.0")
RECORD_PROB = (INIT_ALPHA > 0.0) or (os.environ.get("ERGO_RECORD_PROB", "0").strip() not in ("0", "", "false", "off"))
LIVE_CFG_PATH = os.environ.get("ERGO_VERIFY_CAP_FILE", "/var/tmp/ergo-patches/verify_cap_live.json")
STATS_OUT_PATH = os.environ.get("ERGO_VERIFY_CAP_STATS", "/var/tmp/ergo-patches/verify_cap_stats.json")

MAX_REQS = 256
MAX_BS = 64
MAX_SPEC = 16
E_TARGET = 256
K_TARGET = 8
LARGE_SENTINEL = 999999

_STATE: dict = {
    "stride": None,         # 1 + num_speculative_tokens
    "n_spec": None,
    "req_live": None,       # [MAX_REQS] int32 GPU
    "batch_live": None,     # [MAX_BS] int32 GPU
    "num_reqs_buf": None,   # [1] int32 GPU
    "cfg_buf": None,        # [4] int32 GPU: [mode (0=off, 1=cumprod, 2=fixed, 3=direct), kmin, kmax, hotrep_on]
    "thr_buf": None,        # [MAX_SPEC] float32 GPU
    "alpha_val": INIT_ALPHA,
    "alpha_buf": None,      # [1] float32 GPU
    "contrib_buf": None,    # [MAX_BS] float32 GPU static pre-AllReduce buffer
    "draft_prob": None,     # [MAX_BS, MAX_SPEC] float32 GPU
    "hotrep_pres": None,    # [512] int32 GPU scratch for coalesced hot-expert replica routing
    "stats_conf": None,     # [MAX_SPEC] float32 GPU
    "stats_prob": None,     # [MAX_SPEC] float32 GPU
    "stats_cnt": None,      # [2] int64 GPU: [steps, sum_k]
    "record_freq": False,
    "freq_list": [],
    "cur_step": -1,
    "step_capped": False,
    "last_poll": 0.0,
    "last_mtime": -1.0,
    "tp_rank": None,
    "logged_marlin": False,
    "logged_spec": False,
}


def _parse_spec_string(spec_str: str, kmin: int, n_spec: int) -> tuple[int, int, int, list[float]]:
    s = (spec_str or "").strip()
    if s in ("", "0", "off", "false"):
        return 0, 0, n_spec, [0.0] * MAX_SPEC
    if s.startswith("conf:"):
        vals = [float(v) for v in s.split(":", 1)[1].split(",") if v.strip()]
        padded = (vals + [vals[-1]] * MAX_SPEC)[:MAX_SPEC]
        return 1, max(0, min(kmin, n_spec)), n_spec, padded
    fk = max(0, min(int(s), n_spec))
    return 2, fk, fk, [0.0] * MAX_SPEC


def _ensure_buffers(device: torch.device, n_spec: int = 5) -> None:
    if _STATE["req_live"] is not None:
        return
    assert not torch.cuda.is_current_stream_capturing(), "verify_cap buffers must be allocated before capture"
    _STATE["n_spec"] = n_spec
    _STATE["stride"] = 1 + n_spec
    _STATE["req_live"] = torch.full((MAX_REQS,), LARGE_SENTINEL, dtype=torch.int32, device=device)
    _STATE["batch_live"] = torch.full((MAX_BS,), LARGE_SENTINEL, dtype=torch.int32, device=device)
    _STATE["num_reqs_buf"] = torch.full((1,), MAX_BS, dtype=torch.int32, device=device)
    mode, kmin, kmax, thr_list = _parse_spec_string(SPEC, KMIN_INIT, n_spec)
    _STATE["cfg_buf"] = torch.tensor([mode, kmin, kmax, 1], dtype=torch.int32, device=device)
    _STATE["thr_buf"] = torch.tensor(thr_list, dtype=torch.float32, device=device)
    _STATE["alpha_buf"] = torch.tensor([INIT_ALPHA], dtype=torch.float32, device=device)
    _STATE["contrib_buf"] = torch.zeros((MAX_BS,), dtype=torch.float32, device=device)
    _STATE["draft_prob"] = torch.ones((MAX_BS, MAX_SPEC), dtype=torch.float32, device=device)
    if _STATE["hotrep_pres"] is None:
        _STATE["hotrep_pres"] = torch.zeros((512,), dtype=torch.int32, device=device)
    _STATE["stats_conf"] = torch.zeros((MAX_SPEC,), dtype=torch.float32, device=device)
    _STATE["stats_prob"] = torch.zeros((MAX_SPEC,), dtype=torch.float32, device=device)
    _STATE["stats_cnt"] = torch.zeros((2,), dtype=torch.int64, device=device)


def _maybe_reload_live_cfg() -> None:
    if _STATE["tp_rank"] != 0 or _STATE["cfg_buf"] is None:
        return
    now = time.monotonic()
    if now - _STATE["last_poll"] < 0.5:
        return
    _STATE["last_poll"] = now
    try:
        st = os.stat(LIVE_CFG_PATH)
    except FileNotFoundError:
        return
    except Exception:
        return
    if st.st_mtime == _STATE["last_mtime"]:
        return
    _STATE["last_mtime"] = st.st_mtime
    try:
        with open(LIVE_CFG_PATH, "r") as f:
            d = json.load(f)
        n_spec = _STATE["n_spec"] or 5
        cnt_cpu = _STATE["stats_cnt"].cpu().tolist()
        conf_cpu = _STATE["stats_conf"][:n_spec].cpu().tolist()
        prob_cpu = _STATE["stats_prob"][:n_spec].cpu().tolist()
        steps = max(int(cnt_cpu[0]), 0)
        if steps > 0:
            out = {
                "ts": time.time(),
                "steps": steps,
                "avg_live_k": round(cnt_cpu[1] / steps, 4),
                "avg_conf_by_pos": [round(x / steps, 4) for x in conf_cpu],
                "avg_prob_by_pos": [round(x / steps, 4) for x in prob_cpu] if RECORD_PROB else [],
            }
            tmp = STATS_OUT_PATH + ".tmp"
            with open(tmp, "w") as sf:
                json.dump(out, sf)
            os.replace(tmp, STATS_OUT_PATH)
        _STATE["stats_cnt"].zero_()
        _STATE["stats_conf"].zero_()
        _STATE["stats_prob"].zero_()

        spec_s = str(d.get("spec", SPEC))
        kmin = int(d.get("kmin", KMIN_INIT))
        mode, km, kx, thr_list = _parse_spec_string(spec_s, kmin, n_spec)
        if "kmax" in d:
            kx = max(km, min(int(d["kmax"]), n_spec))
        if "thr" in d:
            raw_t = d["thr"]
            vals = [float(x) for x in raw_t] if isinstance(raw_t, list) else [float(raw_t)]
            thr_list = (vals + [vals[-1]] * MAX_SPEC)[:MAX_SPEC]
            mode = 1
        if "mode" in d:
            mode = int(d["mode"])
        alpha_val = float(d.get("alpha", INIT_ALPHA))
        _STATE["alpha_val"] = alpha_val
        if d.get("save_freq"):
            if _STATE["freq_list"]:
                freq_path = str(d["save_freq"])
                torch.save(_STATE["freq_list"], freq_path)
                print(f"[ergo_opt.verify_cap] SAVED {len(_STATE['freq_list'])} prefill layer histograms to {freq_path}", flush=True)
                _STATE["freq_list"] = []
        _STATE["record_freq"] = bool(d.get("record_freq", False))
        hotrep_on = 1 if int(d.get("hotrep", 1)) != 0 else 0
        cfg_t = torch.tensor([mode, km, kx, hotrep_on], dtype=torch.int32, device=_STATE["cfg_buf"].device)
        thr_t = torch.tensor(thr_list, dtype=torch.float32, device=_STATE["thr_buf"].device)
        alpha_t = torch.tensor([alpha_val], dtype=torch.float32, device=_STATE["alpha_buf"].device)
        _STATE["cfg_buf"].copy_(cfg_t)
        _STATE["thr_buf"].copy_(thr_t)
        _STATE["alpha_buf"].copy_(alpha_t)
        print(
            f"[ergo_opt.verify_cap] RELOADED live cfg: mode={mode} kmin={km} kmax={kx} hotrep={hotrep_on} alpha={alpha_val} thr={thr_list[:n_spec]}",
            flush=True,
        )
    except Exception as exc:
        print(f"[ergo_opt.verify_cap] live reload error: {exc!r}", flush=True)


@triton.jit
def _compute_live_contrib_kernel(
    CONF_ptr,          # [max_reqs, conf_stride] float32/bf16
    conf_stride,
    CFG_ptr,           # [4] int32: [mode, kmin, kmax, hotrep_on]
    THR_ptr,           # [MAX_SPEC] float32
    STATS_CONF_ptr,    # [MAX_SPEC] float32
    STATS_CNT_ptr,     # [2] int64: [steps, sum_k]
    OUT_ptr,           # [num_reqs] float32
    num_reqs,
    N_SPEC: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    r = tl.arange(0, BLOCK_R)
    rmask = r < num_reqs
    mode = tl.load(CFG_ptr + 0)
    kmin = tl.load(CFG_ptr + 1)
    kmax = tl.load(CFG_ptr + 2)
    hr_on = tl.load(CFG_ptr + 3)

    cum = tl.full([BLOCK_R], 1.0, dtype=tl.float32)
    pass_cum = tl.full([BLOCK_R], 1, dtype=tl.int32)
    pass_dir = tl.full([BLOCK_R], 1, dtype=tl.int32)
    k_cum = tl.zeros([BLOCK_R], dtype=tl.int32)
    k_dir = tl.zeros([BLOCK_R], dtype=tl.int32)

    for s in tl.static_range(N_SPEC):
        c = tl.load(CONF_ptr + r * conf_stride + s, mask=rmask, other=1.0).to(tl.float32)
        c = tl.minimum(tl.maximum(c, 1e-4), 1.0)
        cum = cum * c
        thr_s = tl.load(THR_ptr + s)
        pass_cum = pass_cum & tl.where(cum >= thr_s, 1, 0)
        pass_dir = pass_dir & tl.where(c >= thr_s, 1, 0)
        k_cum = k_cum + pass_cum
        k_dir = k_dir + pass_dir
        c0 = tl.sum(tl.where(r == 0, c, 0.0), axis=0)
        tl.store(STATS_CONF_ptr + s, tl.load(STATS_CONF_ptr + s) + c0)

    k_dyn = tl.where(mode == 3, k_dir, k_cum)
    k_dyn = tl.minimum(tl.maximum(k_dyn, kmin), kmax)
    k_fixed = tl.minimum(tl.maximum(kmax, 0), N_SPEC)
    k = tl.where(mode == 0, N_SPEC, tl.where(mode == 2, k_fixed, k_dyn))
    live_rows = k + 1
    hr_bit = tl.where(hr_on == 0, 1024, 0)
    tl.store(OUT_ptr + r, (live_rows + hr_bit).to(tl.float32), mask=rmask)

    k0 = tl.sum(tl.where(r == 0, k, 0), axis=0).to(tl.int64)
    tl.store(STATS_CNT_ptr + 0, tl.load(STATS_CNT_ptr + 0) + 1)
    tl.store(STATS_CNT_ptr + 1, tl.load(STATS_CNT_ptr + 1) + k0)


@triton.jit
def _unpack_and_scatter_live_kernel(
    AR_OUT_ptr,          # [num_reqs] float32 from AllReduce
    CFG_ptr,             # [4] int32 (updates CFG_ptr[3] = hotrep_on)
    sample_idx_map_ptr,  # [num_reqs * n_spec] int64
    req_live_ptr,        # [MAX_REQS] int32
    num_reqs,
    n_spec,
    MAX_R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    raw0 = (tl.load(AR_OUT_ptr + 0) + 0.5).to(tl.int32)
    tl.store(CFG_ptr + 3, tl.where(raw0 >= 1024, 0, 1))
    r = tl.arange(0, BLOCK_R)
    mask = r < num_reqs
    raw = (tl.load(AR_OUT_ptr + r, mask=mask, other=999999.0) + 0.5).to(tl.int32)
    val = raw & 1023
    req_state = tl.load(sample_idx_map_ptr + r * n_spec, mask=mask, other=-1)
    valid = mask & (req_state >= 0) & (req_state < MAX_R)
    tl.store(req_live_ptr + tl.maximum(req_state, 0), val, mask=valid)


@triton.jit
def _remap_dead_rows_kernel(
    W_ptr,
    I_ptr,
    LIVE_ptr,
    NREQS_ptr,
    M,
    SW: tl.constexpr,
    SI: tl.constexpr,
    STRIDE_R: tl.constexpr,
    MAX_B: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.arange(0, BLOCK)
    rmask = r < M
    req = r // STRIDE_R
    pos = r % STRIDE_R
    in_b = req < MAX_B
    live = tl.load(LIVE_ptr + tl.minimum(req, MAX_B - 1), mask=rmask & in_b, other=999999)
    nreqs = tl.load(NREQS_ptr)
    dead = rmask & (pos >= live)
    anchor = tl.where(req < nreqs, req * STRIDE_R, 0)
    for k in tl.static_range(TOPK):
        w = tl.load(W_ptr + anchor * SW + k, mask=dead, other=0.0)
        idx = tl.load(I_ptr + anchor * SI + k, mask=dead, other=0)
        tl.store(W_ptr + r * SW + k, w, mask=dead)
        tl.store(I_ptr + r * SI + k, idx, mask=dead)


def _record_live_from_confidence(speculator, num_reqs: int, confidence: torch.Tensor | None) -> None:
    if not ENABLED or num_reqs <= 0 or confidence is None or num_reqs > MAX_BS:
        return
    device = speculator.device
    n_spec = speculator.num_speculative_steps
    _ensure_buffers(device, n_spec)

    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce

    tp_rank = get_tensor_model_parallel_rank()
    tp_world = get_tensor_model_parallel_world_size()
    _STATE["tp_rank"] = tp_rank

    contrib = _STATE["contrib_buf"][:num_reqs]
    blk_r = triton.next_power_of_2(max(num_reqs, 16))

    if tp_rank == 0:
        if _STATE["alpha_val"] == 0.0 and not RECORD_PROB:
            _compute_live_contrib_kernel[(1,)](
                confidence,
                confidence.stride(0),
                _STATE["cfg_buf"],
                _STATE["thr_buf"],
                _STATE["stats_conf"],
                _STATE["stats_cnt"],
                contrib,
                num_reqs,
                N_SPEC=n_spec,
                BLOCK_R=blk_r,
                num_warps=1,
            )
        else:
            cfg_buf = _STATE["cfg_buf"]
            thr_buf = _STATE["thr_buf"]
            alpha = _STATE["alpha_buf"][0]
            conf_f = confidence[:num_reqs, :n_spec].float().clamp(1e-4, 1.0)
            prob_f = _STATE["draft_prob"][:num_reqs, :n_spec].float().clamp(1e-4, 1.0)
            eff_f = torch.pow(conf_f, 1.0 - alpha) * torch.pow(prob_f, alpha)
            cum = torch.cumprod(eff_f, dim=-1)
            k_cum = (cum >= thr_buf[:n_spec]).to(torch.int32).cumprod(dim=-1).sum(dim=-1)
            k_dir = (eff_f >= thr_buf[:n_spec]).to(torch.int32).cumprod(dim=-1).sum(dim=-1)
            mode, kmin, kmax = cfg_buf[0], cfg_buf[1], cfg_buf[2]
            k_dyn = torch.minimum(torch.maximum(torch.where(mode == 3, k_dir, k_cum), kmin), kmax)
            k_fixed = torch.clamp(kmax, 0, n_spec)
            k = torch.where(mode == 0, n_spec, torch.where(mode == 2, k_fixed, k_dyn))
            live_rows = k + 1
            _STATE["stats_conf"][:n_spec].add_(conf_f[0])
            _STATE["stats_prob"][:n_spec].add_(prob_f[0])
            _STATE["stats_cnt"][0].add_(1)
            _STATE["stats_cnt"][1].add_(k[0].to(torch.int64))
            hr_off_bit = torch.where(cfg_buf[3] == 0, 1024, 0)
            contrib.copy_((live_rows + hr_off_bit).to(torch.float32))
    else:
        contrib.zero_()

    ar_out = tensor_model_parallel_all_reduce(contrib) if tp_world > 1 else contrib

    _unpack_and_scatter_live_kernel[(1,)](
        ar_out,
        _STATE["cfg_buf"],
        speculator.sample_idx_mapping,
        _STATE["req_live"],
        num_reqs,
        n_spec,
        MAX_R=MAX_REQS,
        BLOCK_R=blk_r,
        num_warps=1,
    )


def install_markov_prob(qd_module) -> None:
    if not ENABLED or not RECORD_PROB:
        return
    cls = qd_module.DSparkMarkovHead
    if getattr(cls, "_ergo_vcap_prob_patched", False):
        return
    cls._ergo_vcap_prob_patched = True
    orig_apply = cls.apply_bias_gathered

    def apply_bias_gathered(self, markov_embed, logits, values, index, scale: float = 1.0):
        out = orig_apply(self, markov_embed, logits, values, index, scale)
        step = _STATE["cur_step"]
        dp = _STATE["draft_prob"]
        if step >= 0 and dp is not None and _STATE["tp_rank"] == 0 and step < MAX_SPEC:
            n = min(int(index.shape[0]), MAX_BS)
            cand_logits = out[:n].gather(1, index[:n]).float()
            top1_p = torch.softmax(cand_logits, dim=-1).amax(dim=-1)
            dp[:n, step].copy_(top1_p)
            _STATE["cur_step"] = step + 1
        return out

    cls.apply_bias_gathered = apply_bias_gathered


def install_dspark_speculator(dspec_module) -> None:
    if not ENABLED:
        return
    cls = dspec_module.DSparkSpeculator
    if getattr(cls, "_ergo_verify_cap_patched", False):
        return
    cls._ergo_verify_cap_patched = True

    orig_load = cls.load_draft_model
    orig_seq = cls._sample_sequential
    orig_seq_topk = cls._sample_sequential_topk

    def load_draft_model(self, target_model, target_attn_layer_names):
        model = orig_load(self, target_model, target_attn_layer_names)
        from vllm.distributed import get_tensor_model_parallel_rank

        _STATE["tp_rank"] = get_tensor_model_parallel_rank()
        _ensure_buffers(self.device, self.num_speculative_steps)
        if model.model.confidence_head is not None:
            self.use_confidence_head = True
            self.use_acceptance_estimator = False
            if self.draft_token_confidence_probs is None:
                self.draft_token_confidence_probs = torch.ones(
                    (self.max_num_reqs, self.num_speculative_steps),
                    dtype=torch.float32,
                    device=self.device,
                )
        if not _STATE["logged_spec"] and _STATE["tp_rank"] == 0:
            _STATE["logged_spec"] = True
            print(
                f"[ergo_opt.verify_cap] ARMED Triton-fused ({SPEC}, kmin={KMIN_INIT}, stride={_STATE['stride']}, "
                f"record_prob={RECORD_PROB}, use_confidence_head={self.use_confidence_head}, live_file={LIVE_CFG_PATH})",
                flush=True,
            )
        return model

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        orig_seq(self, num_reqs, head_hidden)
        if self._draft_topk is None:
            conf = self.draft_token_confidence_probs if self.use_confidence_head else None
            _record_live_from_confidence(self, num_reqs, conf)

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if RECORD_PROB:
            _STATE["cur_step"] = 0
            try:
                orig_seq_topk(self, num_reqs, head_hidden)
            finally:
                _STATE["cur_step"] = -1
        else:
            orig_seq_topk(self, num_reqs, head_hidden)
        conf = self.draft_token_confidence_probs if self.use_confidence_head else None
        _record_live_from_confidence(self, num_reqs, conf)

    cls.load_draft_model = load_draft_model
    cls._sample_sequential = _sample_sequential
    cls._sample_sequential_topk = _sample_sequential_topk


@triton.jit
def _coalesced_hotrep_v2_decode_kernel(
    I_ptr,
    PRES_ptr,
    CFG_ptr,
    LOG2PRIM_ptr,
    HOT_PRIM_ptr,
    HOT_ALT1_ptr,
    HOT_ALT2_ptr,
    total_n,
    N_HOT: tl.constexpr,
    PER_RANK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    hr_on = tl.load(CFG_ptr + 3) != 0
    e_offs = tl.arange(0, 512)
    tl.store(PRES_ptr + e_offs, 0)
    tl.debug_barrier()

    offs = tl.arange(0, BLOCK_N)
    valid = offs < total_n
    log_ids = tl.load(I_ptr + offs, mask=valid, other=-1)
    valid_log = valid & (log_ids >= 0) & (log_ids < 256)
    ids = tl.where(
        valid_log,
        tl.load(LOG2PRIM_ptr + tl.maximum(log_ids, 0), mask=valid_log, other=-1),
        log_ids,
    )
    tl.store(PRES_ptr + tl.maximum(ids, 0), 1, mask=valid & (ids >= 0) & (ids < 512))
    tl.debug_barrier()

    if hr_on:
        r_vec = tl.arange(0, 8)
        s_vec = tl.arange(0, 64)
        grid_idx = r_vec[:, None] * PER_RANK + s_vec[None, :]
        grid_mask = s_vec[None, :] < PER_RANK
        pres_2d = tl.load(PRES_ptr + grid_idx, mask=grid_mask, other=0)
        rank_load = tl.sum(pres_2d, axis=1)

        # Pass 1: 3-way coalesced greedy min-load assignment
        for h in range(N_HOT):
            p_slot = tl.load(HOT_PRIM_ptr + h)
            is_act = tl.load(PRES_ptr + p_slot) > 0
            a1_slot = tl.load(HOT_ALT1_ptr + h)
            a2_slot = tl.load(HOT_ALT2_ptr + h)
            has_a2 = a2_slot != a1_slot
            r0 = p_slot // PER_RANK
            r1 = a1_slot // PER_RANK
            r2 = a2_slot // PER_RANK
            l0 = tl.sum(tl.where(r_vec == r0, rank_load, 0), axis=0)
            l1 = tl.sum(tl.where(r_vec == r1, rank_load, 0), axis=0)
            l2 = tl.where(has_a2, tl.sum(tl.where(r_vec == r2, rank_load, 0), axis=0), 999999)
            pick_a1 = is_act & (l1 < l0) & (l1 <= l2)
            pick_a2 = is_act & has_a2 & (l2 < l0) & (l2 < l1)
            moved = pick_a1 | pick_a2
            tgt_slot = tl.where(pick_a2, a2_slot, tl.where(pick_a1, a1_slot, p_slot))
            tgt_r = tl.where(pick_a2, r2, tl.where(pick_a1, r1, r0))
            ids = tl.where(moved & valid & (ids == p_slot), tgt_slot, ids)
            rank_load = tl.where(moved & (r_vec == r0), rank_load - 1, rank_load)
            rank_load = tl.where(moved & (r_vec == tgt_r), rank_load + 1, rank_load)

        # Pass 2: strict max-reduction 3-way refinement (only moves when cur_l >= min_l + 2)
        for h in range(N_HOT):
            p_slot = tl.load(HOT_PRIM_ptr + h)
            is_act = tl.load(PRES_ptr + p_slot) > 0
            a1_slot = tl.load(HOT_ALT1_ptr + h)
            a2_slot = tl.load(HOT_ALT2_ptr + h)
            has_a2 = a2_slot != a1_slot
            r0 = p_slot // PER_RANK
            r1 = a1_slot // PER_RANK
            r2 = a2_slot // PER_RANK
            on_a1 = tl.sum(tl.where(valid & (ids == a1_slot), 1, 0), axis=0) > 0
            on_a2 = has_a2 & (tl.sum(tl.where(valid & (ids == a2_slot), 1, 0), axis=0) > 0)
            cur_slot = tl.where(on_a2, a2_slot, tl.where(on_a1, a1_slot, p_slot))
            cur_r = tl.where(on_a2, r2, tl.where(on_a1, r1, r0))
            l0 = tl.sum(tl.where(r_vec == r0, rank_load, 0), axis=0)
            l1 = tl.sum(tl.where(r_vec == r1, rank_load, 0), axis=0)
            l2 = tl.where(has_a2, tl.sum(tl.where(r_vec == r2, rank_load, 0), axis=0), 999999)
            cur_l = tl.where(on_a2, l2, tl.where(on_a1, l1, l0))
            min_l = tl.minimum(l0, tl.minimum(l1, l2))
            do_move = is_act & (cur_l >= min_l + 2)
            new_slot = tl.where(l0 == min_l, p_slot, tl.where(l1 == min_l, a1_slot, a2_slot))
            new_r = tl.where(l0 == min_l, r0, tl.where(l1 == min_l, r1, r2))
            ids = tl.where(do_move & valid & (ids == cur_slot), new_slot, ids)
            rank_load = tl.where(do_move & (r_vec == cur_r), rank_load - 1, rank_load)
            rank_load = tl.where(do_move & (r_vec == new_r), rank_load + 1, rank_load)

    tl.store(I_ptr + offs, ids, mask=valid)


@triton.jit
def _striped_hotrep_v2_prefill_kernel(
    I_ptr,
    LOG_CYCLE_ptr,  # [256 * 6] int32: lcm(1,2,3)=6 exact striping table
    CFG_ptr,
    total_n,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    hr_on = tl.load(CFG_ptr + 3) != 0
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_n
    ids = tl.load(I_ptr + idx, mask=mask, other=-1)
    valid_id = mask & (ids >= 0) & (ids < 256)
    row = idx // TOPK
    cyc = tl.where(hr_on, row % 6, 0)
    phys = tl.load(LOG_CYCLE_ptr + tl.maximum(ids, 0) * 6 + cyc, mask=valid_id, other=ids)
    tl.store(I_ptr + idx, tl.where(valid_id, phys, ids), mask=mask)


@triton.jit
def _coalesced_hotrep_decode_kernel(
    I_ptr,
    PRES_ptr,
    CFG_ptr,
    HOT_PRIM_ptr,
    HOT_ALT_ptr,
    total_n,
    N_HOT: tl.constexpr,
    PER_RANK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    hr_on = tl.load(CFG_ptr + 3) != 0
    e_offs = tl.arange(0, 512)
    tl.store(PRES_ptr + e_offs, 0)
    tl.debug_barrier()

    offs = tl.arange(0, BLOCK_N)
    valid = offs < total_n
    ids = tl.load(I_ptr + offs, mask=valid, other=-1)
    tl.store(PRES_ptr + tl.maximum(ids, 0), 1, mask=valid & (ids >= 0) & (ids < 512))
    tl.debug_barrier()

    r_vec = tl.arange(0, 8)
    s_vec = tl.arange(0, 64)
    grid_idx = r_vec[:, None] * PER_RANK + s_vec[None, :]
    grid_mask = s_vec[None, :] < PER_RANK
    pres_2d = tl.load(PRES_ptr + grid_idx, mask=grid_mask, other=0)
    rank_load = tl.sum(pres_2d, axis=1)

    for h in range(N_HOT):
        p_slot = tl.load(HOT_PRIM_ptr + h)
        is_act = tl.load(PRES_ptr + p_slot) > 0
        a_slot = tl.load(HOT_ALT_ptr + h)
        r0 = p_slot // PER_RANK
        r1 = a_slot // PER_RANK
        l0 = tl.sum(tl.where(r_vec == r0, rank_load, 0), axis=0)
        l1 = tl.sum(tl.where(r_vec == r1, rank_load, 0), axis=0)
        do_swap = hr_on & is_act & (l0 > l1)
        ids = tl.where(do_swap & valid & (ids == p_slot), a_slot, ids)
        rank_load = tl.where(do_swap & (r_vec == r0), rank_load - 1, rank_load)
        rank_load = tl.where(do_swap & (r_vec == r1), rank_load + 1, rank_load)

    for h in range(N_HOT):
        p_slot = tl.load(HOT_PRIM_ptr + h)
        is_act = tl.load(PRES_ptr + p_slot) > 0
        a_slot = tl.load(HOT_ALT_ptr + h)
        r0 = p_slot // PER_RANK
        r1 = a_slot // PER_RANK
        l0 = tl.sum(tl.where(r_vec == r0, rank_load, 0), axis=0)
        l1 = tl.sum(tl.where(r_vec == r1, rank_load, 0), axis=0)
        on_a = tl.sum(tl.where(valid & (ids == a_slot), 1, 0), axis=0) > 0
        fwd = hr_on & is_act & (~on_a) & (l0 > l1 + 1)
        rev = hr_on & is_act & on_a & (l1 > l0 + 1)
        ids = tl.where(fwd & valid & (ids == p_slot), a_slot, ids)
        ids = tl.where(rev & valid & (ids == a_slot), p_slot, ids)
        delta0 = tl.where(fwd, -1, tl.where(rev, 1, 0))
        rank_load = tl.where(r_vec == r0, rank_load + delta0, rank_load)
        rank_load = tl.where(r_vec == r1, rank_load - delta0, rank_load)

    tl.store(I_ptr + offs, ids, mask=valid)


@triton.jit
def _striped_hotrep_prefill_kernel(
    I_ptr,
    ALT_MAP_ptr,
    CFG_ptr,
    total_n,
    TOPK: tl.constexpr,
    N_PHYS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    hr_on = tl.load(CFG_ptr + 3) != 0
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_n
    ids = tl.load(I_ptr + idx, mask=mask, other=-1)
    row = idx // TOPK
    valid_id = mask & hr_on & ((row & 1) == 1) & (ids >= 0) & (ids < N_PHYS)
    alt = tl.load(ALT_MAP_ptr + tl.maximum(ids, 0), mask=valid_id, other=ids)
    out = tl.where(valid_id, alt, ids)
    tl.store(I_ptr + idx, out, mask=mask)


def _wrap_experts_cls_verify_cap(cls, label: str) -> None:
    attr = f"_ergo_{label}_vcap_patched"
    if getattr(cls, attr, False):
        return
    setattr(cls, attr, True)
    orig_apply = cls.apply

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta,
        apply_router_weight_on_input: bool,
    ):
        stride = _STATE["stride"]
        batch_live = _STATE["batch_live"]
        num_reqs_buf = _STATE["num_reqs_buf"]
        m = topk_ids.shape[0] if topk_ids.ndim == 2 else 0
        if (
            stride is not None
            and batch_live is not None
            and num_reqs_buf is not None
            and global_num_experts >= E_TARGET
            and topk_ids.shape[-1] == K_TARGET
            and 0 < m <= MAX_BS * stride
            and topk_weights.is_contiguous()
            and topk_ids.is_contiguous()
        ):
            if torch.cuda.is_current_stream_capturing() and not _STATE["logged_marlin"] and _STATE["tp_rank"] == 0:
                _STATE["logged_marlin"] = True
                print(
                    f"[ergo_opt.verify_cap] {label} dead-row remap captured into CUDA graph (M={m}, stride={stride})",
                    flush=True,
                )
            _remap_dead_rows_kernel[(1,)](
                topk_weights,
                topk_ids,
                batch_live,
                num_reqs_buf,
                m,
                SW=topk_weights.stride(0),
                SI=topk_ids.stride(0),
                STRIDE_R=stride,
                MAX_B=MAX_BS,
                TOPK=K_TARGET,
                BLOCK=triton.next_power_of_2(max(m, 16)),
            )
        elif (
            _STATE.get("record_freq", False)
            and _STATE["tp_rank"] == 0
            and m >= 512
            and not torch.cuda.is_current_stream_capturing()
        ):
            hist = torch.bincount(topk_ids.reshape(-1).clamp(min=0), minlength=global_num_experts)[:global_num_experts].cpu()
            _STATE["freq_list"].append(hist)

        hotrep_v2 = getattr(self, "_ergo_hotrep_v2", None)
        if hotrep_v2 is not None and m > 0 and topk_ids.shape[-1] == K_TARGET and topk_ids.is_contiguous():
            l2p, hp, ha1, ha2, log_cycle, per_rank, n_phys = hotrep_v2
            if _STATE["hotrep_pres"] is None and not torch.cuda.is_current_stream_capturing():
                _ensure_buffers(topk_ids.device)
            pres = _STATE["hotrep_pres"]
            cfg_buf = _STATE["cfg_buf"]
            total_n = m * K_TARGET
            if pres is not None and cfg_buf is not None:
                if total_n <= 1024:
                    _coalesced_hotrep_v2_decode_kernel[(1,)](
                        topk_ids,
                        pres,
                        cfg_buf,
                        l2p,
                        hp,
                        ha1,
                        ha2,
                        total_n,
                        N_HOT=int(hp.numel()),
                        PER_RANK=per_rank,
                        BLOCK_N=triton.next_power_of_2(max(total_n, 64)),
                        num_warps=4,
                    )
                else:
                    blk = 256
                    grid = ((total_n + blk - 1) // blk,)
                    _striped_hotrep_v2_prefill_kernel[grid](
                        topk_ids,
                        log_cycle,
                        cfg_buf,
                        total_n,
                        TOPK=K_TARGET,
                        BLOCK=blk,
                    )
        else:
            hotrep = getattr(self, "_ergo_hotrep", None)
            if hotrep is not None and m > 0 and topk_ids.shape[-1] == K_TARGET and topk_ids.is_contiguous():
                hp, ha, alt_map, per_rank, n_phys = hotrep
                if _STATE["hotrep_pres"] is None and not torch.cuda.is_current_stream_capturing():
                    _ensure_buffers(topk_ids.device)
                pres = _STATE["hotrep_pres"]
                cfg_buf = _STATE["cfg_buf"]
                total_n = m * K_TARGET
                if pres is not None and cfg_buf is not None:
                    if total_n <= 1024:
                        _coalesced_hotrep_decode_kernel[(1,)](
                            topk_ids,
                            pres,
                            cfg_buf,
                            hp,
                            ha,
                            total_n,
                            N_HOT=int(hp.numel()),
                            PER_RANK=per_rank,
                            BLOCK_N=triton.next_power_of_2(max(total_n, 64)),
                            num_warps=4,
                        )
                    else:
                        blk = 256
                        grid = ((total_n + blk - 1) // blk,)
                        _striped_hotrep_prefill_kernel[grid](
                            topk_ids,
                            alt_map,
                            cfg_buf,
                            total_n,
                            TOPK=K_TARGET,
                            N_PHYS=n_phys,
                            BLOCK=blk,
                        )
        return orig_apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )

    cls.apply = apply


def install_marlin_verify_cap(marlin_moe_module) -> None:
    if not ENABLED:
        return
    _wrap_experts_cls_verify_cap(marlin_moe_module.MarlinExperts, "Marlin")


def install_humming_verify_cap(hum_module) -> None:
    if not ENABLED:
        return
    _wrap_experts_cls_verify_cap(hum_module.HummingIndexedExperts, "HummingIndexed")
    _wrap_experts_cls_verify_cap(hum_module.HummingGroupedExperts, "HummingGrouped")


def install_model_runner(mr_module) -> None:
    if not ENABLED:
        return
    cls = mr_module.GPUModelRunner
    if getattr(cls, "_ergo_verify_cap_patched", False):
        return
    cls._ergo_verify_cap_patched = True
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        st = getattr(self, "step_timing", None)
        if st is not None and not getattr(st, "_ergo_verify_cap_patched", False):
            st._ergo_verify_cap_patched = True
            orig_rb = st.record_batch

            def record_batch(input_batch, is_full_cg: bool):
                res = orig_rb(input_batch, is_full_cg)
                stride = _STATE["stride"]
                req_live = _STATE["req_live"]
                batch_live = _STATE["batch_live"]
                num_reqs_buf = _STATE["num_reqs_buf"]
                if (
                    stride is not None
                    and req_live is not None
                    and batch_live is not None
                    and num_reqs_buf is not None
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    _maybe_reload_live_cfg()
                    num_reqs = input_batch.num_reqs
                    cu_np = input_batch.cu_num_logits_np
                    is_uniform_spec = (
                        num_reqs > 0
                        and num_reqs <= MAX_BS
                        and input_batch.num_draft_tokens > 0
                        and not input_batch.has_prefill
                        and cu_np is not None
                        and len(cu_np) == num_reqs + 1
                        and int(cu_np[-1]) == num_reqs * stride
                        and input_batch.num_tokens_after_padding <= MAX_BS * stride
                    )
                    if is_uniform_spec:
                        batch_live.zero_()
                        idx_map = input_batch.idx_mapping[:num_reqs]
                        batch_live[:num_reqs].copy_(req_live.index_select(0, idx_map))
                        num_reqs_buf.fill_(num_reqs)
                        _STATE["step_capped"] = True
                    else:
                        batch_live.fill_(LARGE_SENTINEL)
                        num_reqs_buf.fill_(MAX_BS)
                        _STATE["step_capped"] = False
                return res

            st.record_batch = record_batch

    cls.__init__ = __init__


def install_rejection_sampler(rs_module) -> None:
    if not ENABLED:
        return
    cls = rs_module.RejectionSampler
    if getattr(cls, "_ergo_verify_cap_patched", False):
        return
    cls._ergo_verify_cap_patched = True
    orig_verify = cls._verify

    def _verify(
        self,
        logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        idx_mapping_np,
        expanded_idx_mapping,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        stale_drafts=None,
    ):
        req_live = _STATE["req_live"]
        batch_live = _STATE["batch_live"]
        if req_live is not None:
            if _STATE["step_capped"]:
                live_per_logit = req_live.index_select(0, expanded_idx_mapping)
                cap_stale = expanded_local_pos >= live_per_logit
                stale_drafts = cap_stale if stale_drafts is None else (stale_drafts | cap_stale)
            if idx_mapping.numel() > 0:
                req_live.index_fill_(0, idx_mapping, LARGE_SENTINEL)
        if batch_live is not None:
            batch_live.fill_(LARGE_SENTINEL)
        _STATE["step_capped"] = False
        return orig_verify(
            self,
            logits,
            draft_logits,
            draft_sampled,
            pos,
            cu_num_logits,
            idx_mapping,
            idx_mapping_np,
            expanded_idx_mapping,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            stale_drafts=stale_drafts,
        )

    cls._verify = _verify
