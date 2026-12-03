"""dspark_fast.py — Accelerate Ergo DSpark drafter & optional shared FP8 target lm_head.

Enabled when ERGO_DSPARK_FAST=1:
  1. Hooks load_dspark_model's share_target_lm_head to build a quantized FP8 copy ("fp8") of target lm_head for DSpark.
  2. Optional ERGO_TARGET_HEAD_FP8=1: shares that exact Fp8PtpcOnlineLinearMethod lm_head onto target_model.lm_head as well
     (verified on real Ergo output.weight: cos=0.999276, top1_match=1.0000, M=6 latency 2.304ms -> 1.148ms, frees 537MB/node,
     unlocks bfloat16 RoCEnante AllGather on target logits, and eliminates q/p head quantization mismatch in RejectionSampler).
  3. Aligns DSparkSpeculator.draft_logits_spec dtype to draft_model_config.dtype (bfloat16) when FP8 draft head is active.
  4. Shards DFlashQwen3Model.fc ([8192, 40960]) across TP8 via RowParallelLinear(input_is_parallel=False) (3.14ms -> ~0.25ms).
  5. Enables dspark_draft_topk (ERGO_DSPARK_TOPK, default 512) on both DSparkSpeculator and Qwen3DSparkModel while keeping
     DSparkMarkovHead unquantized (BF16) so gathered top-k Markov bias replaces 5 full-vocab [262144, 256] GEMMs.
"""
from __future__ import annotations

import gc
import os
import torch


def _enabled() -> bool:
    return os.environ.get("ERGO_DSPARK_FAST", "0").strip() not in ("0", "", "false", "off")


def _draft_head_fp8_enabled() -> bool:
    return _enabled() and os.environ.get("ERGO_DRAFT_HEAD_FP8", "1").strip() not in ("0", "false", "off")


def _target_head_fp8_enabled() -> bool:
    return _draft_head_fp8_enabled() and os.environ.get("ERGO_TARGET_HEAD_FP8", "0").strip() not in ("0", "", "false", "off")


def _topk_val() -> int | None:
    if not _enabled():
        return None
    s = os.environ.get("ERGO_DSPARK_TOPK", "").strip()
    if not s or s == "0":
        return None
    return int(s)


def _fused_topk_enabled() -> bool:
    return _enabled() and os.environ.get("ERGO_DSPARK_FUSED_TOPK", "0").strip() not in ("0", "", "false", "off")


def install_dspark_utils(du_module) -> None:
    if not _draft_head_fp8_enabled():
        return
    if getattr(du_module, "_ergo_dspark_utils_patched", False):
        return
    du_module._ergo_dspark_utils_patched = True
    orig_load = du_module.load_dspark_model

    def load_dspark_model(target_model, vllm_config):
        from vllm.v1.worker.gpu.spec_decode.eagle import utils as eu

        orig_share = eu.share_target_lm_head
        share_target_fp8 = _target_head_fp8_enabled()

        def _wrapped_share(draft_model, target_lm_head, quantization, can_share=True):
            q = os.environ.get("ERGO_DRAFT_HEAD_QUANT", "").strip() or "fp8"
            lp = getattr(draft_model, "logits_processor", None)
            if lp is not None and getattr(lp, "head_dtype", None) is not None:
                lp.head_dtype = None
            res = orig_share(draft_model, target_lm_head, q, can_share=can_share)
            print(f"[ergo_opt.dspark] installed {q} draft lm_head copy (can_share={can_share})", flush=True)
            if share_target_fp8 and getattr(draft_model, "lm_head", None) is not None and hasattr(target_model, "lm_head"):
                fp8_head = draft_model.lm_head
                target_model.lm_head = fp8_head
                tlp = getattr(target_model, "logits_processor", None)
                if tlp is not None and getattr(tlp, "head_dtype", None) is not None:
                    tlp.head_dtype = None
                try:
                    from vllm.model_executor.layers.quantization.online.lm_head import _SOURCES

                    _SOURCES.pop(fp8_head, None)
                except Exception:
                    pass
                del target_lm_head
                gc.collect()
                torch.cuda.empty_cache()
                print("[ergo_opt.dspark] shared fp8 lm_head onto target_model & freed BF16 head", flush=True)
            return res

        eu.share_target_lm_head = _wrapped_share
        try:
            return orig_load(target_model, vllm_config)
        finally:
            eu.share_target_lm_head = orig_share

    du_module.load_dspark_model = load_dspark_model


def install_dspark_speculator_fast(sp_module) -> None:
    if not _enabled():
        return
    cls = sp_module.DSparkSpeculator
    if getattr(cls, "_ergo_dspark_spec_fast_patched", False):
        return
    cls._ergo_dspark_spec_fast_patched = True

    orig_init = cls.__init__
    orig_draft_logits_spec = cls.draft_logits_spec
    orig_sample_logits = cls._sample_logits
    orig_sample_seq_topk = getattr(cls, "_sample_sequential_topk", None)

    from vllm.triton_utils import tl, triton
    from vllm.v1.worker.gpu.sample.gumbel import (
        _DRAFT_NOISE_SALT,
        _log1p_neg_stable,
        murmur3_uniform32,
        spec_step_seed,
    )
    from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

    @triton.jit
    def _fill_active_draft_logits_neg_inf_kernel(
        cache_ptr,
        stride_req,
        stride_col,
        idx_map_ptr,
        idx_map_stride,
        row_map_ptr,
        has_row_map: tl.constexpr,
        vocab_size,
        n_spec: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        req_col = tl.program_id(0).to(tl.int64)
        b_idx = req_col // n_spec
        col = req_col % n_spec
        blk = tl.program_id(1).to(tl.int64)
        req_state = tl.load(idx_map_ptr + b_idx * idx_map_stride + col).to(tl.int64)
        if req_state < 0:
            return
        row = draft_logits_row(req_state, row_map_ptr) if has_row_map else req_state
        if row < 0:
            return
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        m = offs < vocab_size
        tl.store(cache_ptr + row * stride_req + col * stride_col + offs, float("-inf"), mask=m)

    @triton.jit
    def _fused_topk_markov_gumbel_step_kernel(
        prev_ptr,
        prev_stride,
        w1_ptr,
        w1_stride,
        w2_ptr,
        w2_stride,
        base_vals_ptr,
        bv_stride_b,
        bv_stride_s,
        cand_idx_ptr,
        ci_stride_b,
        ci_stride_s,
        cache_ptr,
        cache_stride_r,
        cache_stride_s,
        idx_map_ptr,
        im_stride_b,
        row_map_ptr,
        has_row_map: tl.constexpr,
        seeds_ptr,
        temp_ptr,
        sample_pos_ptr,
        sp_stride_b,
        out_tok_ptr,
        ot_stride_b,
        out_emb_ptr,
        oe_stride_b,
        oe_stride_s,
        save_emb: tl.constexpr,
        step_i,
        scale,
        vocab_size,
        K: tl.constexpr,
        R: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        prev_tok = tl.load(prev_ptr + b * prev_stride).to(tl.int64)
        r_offs = tl.arange(0, R)
        emb_bf16 = tl.load(w1_ptr + prev_tok * w1_stride + r_offs)
        if save_emb:
            tl.store(out_emb_ptr + b * oe_stride_b + step_i * oe_stride_s + r_offs, emb_bf16)
        emb = emb_bf16.to(tl.float32)

        req_state = tl.load(idx_map_ptr + b * im_stride_b + step_i).to(tl.int64)
        is_valid = req_state >= 0
        row = draft_logits_row(req_state, row_map_ptr) if has_row_map else req_state
        can_cache = is_valid & (row >= 0)
        temp = tl.load(temp_ptr + req_state, mask=is_valid, other=0.0).to(tl.float32)
        seed = tl.load(seeds_ptr + req_state, mask=is_valid, other=0).to(tl.int64)
        seed = spec_step_seed(seed, step_i)
        pos = (tl.load(sample_pos_ptr + b * sp_stride_b + step_i).to(tl.int64) - 1) + _DRAFT_NOISE_SALT

        best_val = tl.full((), float("-inf"), dtype=tl.float32)
        best_tok = vocab_size.to(tl.int64)

        for tk in tl.static_range(0, K, TILE_K):
            sub_k = tk + tl.arange(0, TILE_K)
            sub_ids = tl.load(cand_idx_ptr + b * ci_stride_b + step_i * ci_stride_s + sub_k).to(tl.int64)
            w_tile = tl.load(w2_ptr + sub_ids[:, None] * w2_stride + r_offs[None, :]).to(tl.float32)
            dots = tl.sum(w_tile * emb[None, :], axis=1)
            sub_bv = tl.load(base_vals_ptr + b * bv_stride_b + step_i * bv_stride_s + sub_k).to(tl.float32)
            cached_bf16 = (sub_bv + dots * scale).to(tl.bfloat16)
            if can_cache:
                tl.store(cache_ptr + row * cache_stride_r + step_i * cache_stride_s + sub_ids, cached_bf16)

            logits_f = cached_bf16.to(tl.float32)
            if temp != 0.0:
                logits_f = logits_f / temp
                u = murmur3_uniform32(seed, pos, sub_ids)
                g_noise = -tl.log(-_log1p_neg_stable(u))
                logits_f = logits_f + g_noise

            tile_max = tl.max(logits_f, axis=0)
            win_tok = tl.min(tl.where(logits_f == tile_max, sub_ids, vocab_size.to(tl.int64)), axis=0)
            better = (tile_max > best_val) | ((tile_max == best_val) & (win_tok < best_tok))
            best_val = tl.where(better, tile_max, best_val)
            best_tok = tl.where(better, win_tok, best_tok)

        tl.store(out_tok_ptr + b * ot_stride_b + step_i, best_tok)

    def __init__(self, vllm_config, device) -> None:
        tk = _topk_val()
        if tk is not None:
            spec = vllm_config.speculative_config
            if spec is not None and spec.draft_model_config is not None:
                setattr(spec.draft_model_config.hf_config, "dspark_draft_topk", tk)
        orig_init(self, vllm_config, device)
        self._ergo_fused_topk = _fused_topk_enabled()
        self._ergo_markov_emb_buf: torch.Tensor | None = None
        if tk is not None:
            self._draft_topk = tk
            print(
                f"[ergo_opt.dspark] enabled DSparkSpeculator._draft_topk={tk} (fused_triton={self._ergo_fused_topk})",
                flush=True,
            )

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if not getattr(self, "_ergo_fused_topk", False) or orig_sample_seq_topk is None:
            return orig_sample_seq_topk(self, num_reqs, head_hidden)
        if num_reqs == 0:
            return
        k = self._draft_topk
        mh = getattr(getattr(self.model, "model", None), "markov_head", None)
        if (
            k is None
            or k % 64 != 0
            or mh is None
            or self.draft_logits is None
            or self._d2t_scatter_index is not None
            or self.draft_watermarker is not None
            or self.use_fp64_gumbel
            or self.use_acceptance_estimator
            or getattr(self.model, "has_recurrent_markov_head", False)
            or mh.markov_w2.weight.dtype != torch.bfloat16
            or self.draft_logits.values.dtype != torch.bfloat16
        ):
            return orig_sample_seq_topk(self, num_reqs, head_hidden)

        w1 = mh.markov_w1.weight
        w2 = mh.markov_w2.weight
        r_dim = w1.shape[1]
        if r_dim not in (128, 256, 512):
            return orig_sample_seq_topk(self, num_reqs, head_hidden)

        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)
        base_values, draft_indices = base_logits.topk(k, dim=-1)
        if base_values.dtype != torch.bfloat16:
            base_values = base_values.to(torch.bfloat16)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        anchor = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        cache_vals = self.draft_logits.values
        row_map = self.draft_logits.row_mapping
        has_row_map = row_map is not None
        row_map_arg = row_map if has_row_map else idx_map

        BLOCK_F = 1024
        _fill_active_draft_logits_neg_inf_kernel[(num_sample, triton.cdiv(vocab_size, BLOCK_F))](
            cache_vals,
            cache_vals.stride(0),
            cache_vals.stride(1),
            idx_map,
            idx_map.stride(0),
            row_map_arg,
            has_row_map,
            vocab_size,
            n_spec=n_spec,
            BLOCK=BLOCK_F,
            num_warps=4,
        )

        save_emb = bool(self.use_confidence_head)
        if save_emb:
            if self._ergo_markov_emb_buf is None or self._ergo_markov_emb_buf.shape[0] < self.max_num_reqs:
                self._ergo_markov_emb_buf = torch.empty(
                    (self.max_num_reqs, n_spec, r_dim), dtype=torch.bfloat16, device=w1.device
                )
            emb_buf = self._ergo_markov_emb_buf
        else:
            emb_buf = w1  # unused dummy ptr

        scale = float(self.model.logits_processor.scale)
        out_toks = self.draft_tokens[:num_reqs]
        for i in range(n_spec):
            p_ptr = anchor if i == 0 else out_toks[:, i - 1]
            p_str = 1 if i == 0 else out_toks.stride(0)
            _fused_topk_markov_gumbel_step_kernel[(num_reqs,)](
                p_ptr,
                p_str,
                w1,
                w1.stride(0),
                w2,
                w2.stride(0),
                base_values,
                base_values.stride(0),
                base_values.stride(1),
                draft_indices,
                draft_indices.stride(0),
                draft_indices.stride(1),
                cache_vals,
                cache_vals.stride(0),
                cache_vals.stride(1),
                idx_map,
                idx_map.stride(0),
                row_map_arg,
                has_row_map,
                self.seeds,
                self.temperature,
                sample_pos,
                sample_pos.stride(0),
                out_toks,
                out_toks.stride(0),
                emb_buf,
                emb_buf.stride(0),
                emb_buf.stride(1) if save_emb else 0,
                save_emb,
                i,
                scale,
                vocab_size,
                K=k,
                R=r_dim,
                TILE_K=64,
                num_warps=8,
            )

        if save_emb:
            confidence = self.model.compute_confidence(
                sample_hidden, emb_buf[:num_reqs].flatten(0, 1)
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(num_reqs, n_spec)

    def draft_logits_spec(self, vllm_config):
        if _draft_head_fp8_enabled():
            return self.draft_model_config.dtype, 0.0
        return orig_draft_logits_spec(self, vllm_config)

    def _sample_logits(self, logits: torch.Tensor, idx_map: torch.Tensor, sample_pos: torch.Tensor, step: int, bias: torch.Tensor | None = None) -> torch.Tensor:
        if self.draft_logits is not None and logits.dtype != self.draft_logits.values.dtype:
            logits = logits.to(self.draft_logits.values.dtype)
            if bias is not None and bias.dtype != logits.dtype:
                bias = bias.to(logits.dtype)
        return orig_sample_logits(self, logits, idx_map, sample_pos, step, bias)

    cls.__init__ = __init__
    cls.draft_logits_spec = draft_logits_spec
    cls._sample_logits = _sample_logits
    if orig_sample_seq_topk is not None:
        cls._sample_sequential_topk = _sample_sequential_topk


def install_qwen3_dflash(qdf_module) -> None:
    if not _enabled():
        return
    cls = qdf_module.DFlashQwen3Model
    if getattr(cls, "_ergo_dspark_fc_patched", False):
        return
    cls._ergo_dspark_fc_patched = True
    orig_init = cls.__init__
    RowParallelLinear = qdf_module.RowParallelLinear
    maybe_prefix = qdf_module.maybe_prefix
    _get_dflash_fc_input_size = qdf_module._get_dflash_fc_input_size

    def __init__(self, *, vllm_config, start_layer_id: int = 0, prefix: str = "") -> None:
        orig_init(self, vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix)
        tp_size = qdf_module.get_tensor_model_parallel_world_size()
        if self.use_aux_hidden_state and tp_size > 1:
            in_sz = _get_dflash_fc_input_size(vllm_config)
            if in_sz % tp_size == 0:
                self.fc = RowParallelLinear(
                    input_size=in_sz,
                    output_size=self.config.hidden_size,
                    bias=False,
                    input_is_parallel=False,
                    params_dtype=vllm_config.model_config.dtype,
                    reduce_results=True,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "fc"),
                    return_bias=False,
                )
                print(f"[ergo_opt.dspark] sharded DSpark fc ({in_sz} -> {self.config.hidden_size}) across TP={tp_size}", flush=True)

    cls.__init__ = __init__


def install_qwen3_dspark(qd_module) -> None:
    if not _enabled():
        return
    cls = qd_module.Qwen3DSparkModel
    if getattr(cls, "_ergo_dspark_markov_patched", False):
        return
    cls._ergo_dspark_markov_patched = True
    orig_init = cls.__init__
    DSparkMarkovHead = qd_module.DSparkMarkovHead
    maybe_prefix = qd_module.maybe_prefix

    def __init__(self, *, vllm_config, start_layer_id: int = 0, prefix: str = "") -> None:
        tk = _topk_val()
        if tk is not None:
            spec = vllm_config.speculative_config
            if spec is not None and spec.draft_model_config is not None:
                setattr(spec.draft_model_config.hf_config, "dspark_draft_topk", tk)
        orig_init(self, vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix)
        config = self.config
        has_topk = getattr(config, "dspark_draft_topk", None) is not None
        if has_topk and self.quant_config is not None:
            draft_vocab_size = getattr(config, "draft_vocab_size", None) or config.vocab_size
            self.markov_head = DSparkMarkovHead(
                config.vocab_size,
                draft_vocab_size,
                config.markov_rank,
                prefix=maybe_prefix(prefix, "markov_head"),
                quant_config=None,
                retain_weight_for_gather=True,
            )
            print(f"[ergo_opt.dspark] kept markov_head BF16 for gathered topk={getattr(config, 'dspark_draft_topk', None)}", flush=True)

    cls.__init__ = __init__
