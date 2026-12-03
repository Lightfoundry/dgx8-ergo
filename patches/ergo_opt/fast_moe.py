"""fast_moe.py — Direct single-kernel Triton finalize for Ergo Marlin & Humming MoE + Static 2-way/3-way HotRep + E=256 Router.

Enabled features:
  - ERGO_FAST_FINALIZE=1:
      * MarlinExperts: replaces 10-kernel route_major_moe_output + memcpy32_post with 1 Triton kernel.
      * HummingIndexedExperts / HummingGroupedExperts: fuses per-expert RMSNorm + weighted sum (+ unpermute via inv_perm)
        into 1 zero-allocation Triton kernel, unlocking SM121a Humming MXFP4xMXFP8 grouped GEMM on Ergo.
  - ERGO_STATIC_HOTREP=<path>:
      * Supports v1 (expert_hotrep_24.pt / 32.pt) and v2 (expert_hotrep_32_v2.pt: 4x3-way + 24x2-way swap-refined).
      * When ERGO_LOGICAL_ROUTER=1 and v2 table provides `logical_to_prim`, preserves power-of-two E=256 `gate_kernel`
        and `topkGating<8, 256>` hardware router (-0.42ms/step) while translating logical->physical + 3-way replica
        selection inside our single-block Triton router hook.
  - ERGO_NO_MXFP8_EMUL=1: disables software mxfp8_e4m3_quant_dequant emulation in Marlin W4A16.
"""
from __future__ import annotations

import os
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _direct_expert_rmsnorm_weighted_sum_kernel(
    routes_ptr,        # [R, hidden] contiguous bf16/fp16 (route-major or scatter-permuted)
    routes_stride,
    inv_perm_ptr,      # [M * top_k] int32 if HAS_INV_PERM else unused
    topk_ids_ptr,      # [M, top_k] int32/int64
    topk_ids_stride,
    expert_map_ptr,    # [num_global_experts] int32 (-1 if non-local)
    weights_ptr,       # [M, top_k] float32
    weights_stride,
    scales_ptr,        # [num_local_experts, hidden] float32
    scales_stride,
    out_ptr,           # [M, hidden] bf16/fp16
    out_stride,
    hidden_size,
    eps,
    TOP_K: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(TOP_K):
        expert = tl.load(topk_ids_ptr + token * topk_ids_stride + slot).to(tl.int64)
        is_valid = expert >= 0
        local_expert = expert
        if HAS_EXPERT_MAP:
            local_expert = tl.load(
                expert_map_ptr + tl.maximum(expert, 0), mask=is_valid, other=-1
            ).to(tl.int64)
            is_valid = is_valid & (local_expert >= 0)
        if is_valid:
            flat_slot = token * TOP_K + slot
            if HAS_INV_PERM:
                row_idx = tl.load(inv_perm_ptr + flat_slot).to(tl.int64)
            else:
                row_idx = flat_slot
            x = tl.load(
                routes_ptr + row_idx * routes_stride + cols, mask=mask, other=0.0
            ).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
            scale = tl.load(
                scales_ptr + local_expert * scales_stride + cols, mask=mask, other=0.0
            )
            normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weights_ptr + token * weights_stride + slot).to(tl.float32)
            acc += normed * weight
    tl.store(
        out_ptr + token * out_stride + cols,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def direct_expert_rmsnorm_weighted_sum(
    routes: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    scales: torch.Tensor,
    expert_map: torch.Tensor | None,
    eps: float,
    output: torch.Tensor,
    inv_perm: torch.Tensor | None = None,
) -> None:
    num_tokens, top_k = topk_ids.shape
    if num_tokens == 0:
        return
    hidden_size = output.shape[-1]
    flat_routes = routes.view(-1, hidden_size)
    inv_arg = topk_ids if inv_perm is None else inv_perm.reshape(-1)
    _direct_expert_rmsnorm_weighted_sum_kernel[(num_tokens,)](
        flat_routes,
        flat_routes.stride(0),
        inv_arg,
        topk_ids,
        topk_ids.stride(0),
        topk_ids if expert_map is None else expert_map,
        topk_weights,
        topk_weights.stride(0),
        scales,
        scales.stride(0),
        output,
        output.stride(0),
        hidden_size,
        eps,
        TOP_K=top_k,
        HAS_EXPERT_MAP=expert_map is not None,
        HAS_INV_PERM=inv_perm is not None,
        BLOCK=triton.next_power_of_2(hidden_size),
        num_warps=16 if hidden_size >= 4096 else 8,
    )


def install_marlin(marlin_module) -> None:
    fast_fin = os.environ.get("ERGO_FAST_FINALIZE", "0").strip() not in ("0", "", "false", "off")
    if not fast_fin:
        return
    cls = marlin_module.MarlinExperts
    if getattr(cls, "_ergo_fast_moe_patched", False):
        return
    cls._ergo_fast_moe_patched = True

    orig_apply = cls.apply
    fused_marlin_moe = marlin_module.fused_marlin_moe
    logged = {"done": False}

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
        hooked = self._uses_post_gemm2_hook(hidden_states.shape[0])
        ctx = self._lora_context
        hook = self.post_gemm2_hook
        owner = getattr(hook, "__self__", None) if hook is not None else None
        if (
            hooked
            and ctx is None
            and not apply_router_weight_on_input
            and owner is not None
            and hasattr(owner, "experts")
            and hasattr(owner, "eps")
            and not getattr(owner, "tp_shard_experts", False)
        ):
            routed_experts = owner.experts.routed_experts
            scales = routed_experts.expert_output_norm_scale
            eps = owner.eps
            hidden_in = self._maybe_emulate_act_quant(hidden_states)
            if not logged["done"]:
                logged["done"] = True
                print(
                    f"[ergo_opt.fast_moe] ARMED Marlin direct Triton finalize (emulate_mxfp8={self.emulate_mxfp8_activations})",
                    flush=True,
                )

            def fast_finalize(inp, out, tids, emap):
                direct_expert_rmsnorm_weighted_sum(
                    inp, topk_weights, tids, scales, emap, eps, out
                )

            fused_marlin_moe(
                hidden_states=hidden_in,
                w1=w1,
                w2=w2,
                bias1=self.w1_bias,
                bias2=self.w2_bias,
                w1_scale=self.w1_scale,
                w2_scale=self.w2_scale,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                global_scale1=self.g1_alphas,
                global_scale2=self.g2_alphas,
                w1_zeros=self.w1_zp,
                w2_zeros=self.w2_zp,
                quant_type_id=self.quant_type_id,
                apply_router_weight_on_input=False,
                global_num_experts=global_num_experts,
                activation=activation,
                activation_func=self.activation,
                activation_config=self.activation_config,
                moe_sum=fast_finalize,
                expert_map=expert_map,
                output=output,
                intermediate_cache13=workspace2,
                intermediate_cache2=workspace13,
                mul_topk_weights_in_gemm2=False,
            )
            return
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


def install_humming(hum_module) -> None:
    if getattr(hum_module, "_ergo_humming_patched", False):
        return
    hum_module._ergo_humming_patched = True

    moe_prepare_scatter = hum_module.moe_prepare_scatter
    moe_permute = hum_module.moe_permute

    idx_cls = hum_module.HummingIndexedExperts
    grp_cls = hum_module.HummingGroupedExperts
    orig_idx_apply = idx_cls.apply
    orig_grp_apply = grp_cls.apply
    logged = {"idx": False, "grp": False}

    def idx_apply(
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
        hook = getattr(self, "post_gemm2_hook", None)
        owner = getattr(hook, "__self__", None) if hook is not None else None
        if owner is None or apply_router_weight_on_input or getattr(owner, "tp_shard_experts", False):
            return orig_idx_apply(
                self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                expert_tokens_meta, apply_router_weight_on_input,
            )
        if not logged["idx"]:
            logged["idx"] = True
            print("[ergo_opt.fast_moe] ARMED HummingIndexedExperts + direct Triton RMSNorm finalize", flush=True)

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        buffers = self.prepare_buffers(workspace13, workspace2, topk_ids.size(0), topk_ids.size(1), activation)
        buffers["output"] = output
        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
            topk_ids=topk_ids, expert_map=expert_map, expert_tokens_meta=expert_tokens_meta
        )
        inputs, input_scale, input_scale_2 = self.process_input(
            "w13", inputs=hidden_states, input_scale=a1q_scale, quanted_input=buffers.get("quanted_gate_up_input", None)
        )
        self.humming_forward(
            "w13", inputs=inputs, weight=w1, input_scale=input_scale, input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"], **moe_kwargs1,
        )
        inputs, input_scale, input_scale_2 = self.process_input(
            "w2", inputs=buffers["gate_up_output"], quanted_input=buffers["quanted_down_input"],
            activation=activation, scatter_idx=scatter_idx,
        )
        down_out = buffers["down_output"].view(-1, hidden_states.size(-1))
        self.humming_forward(
            "w2", inputs=inputs, weight=w2, input_scale=input_scale, input_scale_2=input_scale_2,
            outputs=down_out, **moe_kwargs2,
        )
        routed_experts = owner.experts.routed_experts
        direct_expert_rmsnorm_weighted_sum(
            down_out, topk_weights, topk_ids, routed_experts.expert_output_norm_scale,
            expert_map, owner.eps, output, inv_perm=None,
        )

    def grp_apply(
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
        hook = getattr(self, "post_gemm2_hook", None)
        owner = getattr(hook, "__self__", None) if hook is not None else None
        if owner is None or apply_router_weight_on_input or getattr(owner, "tp_shard_experts", False):
            return orig_grp_apply(
                self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                expert_tokens_meta, apply_router_weight_on_input,
            )
        if not logged["grp"]:
            logged["grp"] = True
            print("[ergo_opt.fast_moe] ARMED HummingGroupedExperts + direct Triton RMSNorm unpermute", flush=True)

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        buffers = self.prepare_buffers(workspace13, workspace2, topk_ids.size(0), topk_ids.size(1), activation)
        buffers["output"] = output
        scratch = self._get_permute_scratch()
        if a1q_scale is None:
            assert scratch is not None
            expert_offsets, scatter_idx = moe_prepare_scatter(topk_ids, expert_map, scratch)
            inv_perm = scatter_idx.flatten()
            num_valid_tokens = expert_offsets[-1:]
        else:
            permuted_hidden_states = buffers["quanted_gate_up_input"]
            hidden_states, a1q_scale, expert_offsets, inv_perm, _ = moe_permute(
                hidden_states=hidden_states,
                a1q_scale=a1q_scale,
                topk_ids=topk_ids,
                n_expert=global_num_experts,
                n_local_expert=self.num_experts,
                expert_map=expert_map,
                permuted_hidden_states=permuted_hidden_states,
                scratch=scratch,
            )
            scatter_idx = None
            num_valid_tokens = None

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13", inputs=hidden_states, input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            scatter_idx=scatter_idx, num_valid_tokens=num_valid_tokens,
        )
        self.humming_forward(
            "w13", inputs=inputs, weight=w1, input_scale=input_scale, input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"], valid_shape_m=valid_shape_m, expert_layout=expert_offsets,
            compute_config=self.compute_config_str, tuning_config=self.w13_tuning_config_str,
        )
        inputs, input_scale, input_scale_2 = self.process_input(
            "w2", inputs=buffers["gate_up_output"], quanted_input=buffers["quanted_down_input"],
            activation=activation, num_valid_tokens=expert_offsets[-1:],
        )
        down_out = buffers["down_output"].view(-1, hidden_states.size(-1))
        self.humming_forward(
            "w2", inputs=inputs, weight=w2, input_scale=input_scale, input_scale_2=input_scale_2,
            outputs=buffers["down_output"], valid_shape_m=valid_shape_m, expert_layout=expert_offsets,
            compute_config=self.compute_config_str, tuning_config=self.w2_tuning_config_str,
        )
        routed_experts = owner.experts.routed_experts
        direct_expert_rmsnorm_weighted_sum(
            down_out, topk_weights, topk_ids, routed_experts.expert_output_norm_scale,
            expert_map, owner.eps, output, inv_perm=inv_perm,
        )

    idx_cls.apply = idx_apply
    grp_cls.apply = grp_apply


def install_ergo_model(ergo_model_module) -> None:
    import re

    cls = ergo_model_module.ErgoMoEFeedForward
    causal_cls = ergo_model_module.ErgoForCausalLM
    if getattr(cls, "_ergo_fast_model_patched", False):
        return
    cls._ergo_fast_model_patched = True
    no_emul = os.environ.get("ERGO_NO_MXFP8_EMUL", "0").strip() not in ("0", "", "false", "off")
    hotrep_path = os.environ.get("ERGO_STATIC_HOTREP", "").strip()
    logical_router_env = os.environ.get("ERGO_LOGICAL_ROUTER", "1").strip() not in ("0", "", "false", "off")
    hotrep_data = None
    use_logical_router = False
    if hotrep_path and os.path.isfile(hotrep_path):
        hotrep_data = torch.load(hotrep_path, map_location="cpu")
        use_logical_router = bool(logical_router_env and "logical_to_prim" in hotrep_data)
        print(
            f"[ergo_opt.fast_moe] LOADED static hot-expert table {hotrep_path}: "
            f"n_phys={hotrep_data['n_physical']} n_red={hotrep_data['n_redundant']} per_rank={hotrep_data['per_rank']} "
            f"n_3way={hotrep_data.get('n_3way', 0)} logical_router={use_logical_router}",
            flush=True,
        )

    orig_moe_init = cls.__init__
    orig_post = cls.process_weights_after_loading
    _layer_re = re.compile(r"layers\.(\d+)\.feed_forward")

    def __init__(self, vllm_config, config, prefix: str, sequence_parallel: bool = False) -> None:
        m = _layer_re.search(prefix)
        lid = int(m.group(1)) if m else -1
        if hotrep_data is not None and 1 <= lid <= 63 and not vllm_config.parallel_config.enable_eplb:
            orig_ne = config.num_experts
            config.num_experts = int(hotrep_data["n_physical"])
            if use_logical_router:
                config._ergo_router_experts = orig_ne
            try:
                orig_moe_init(self, vllm_config, config, prefix, sequence_parallel=sequence_parallel)
            finally:
                config.num_experts = orig_ne
                if hasattr(config, "_ergo_router_experts"):
                    delattr(config, "_ergo_router_experts")
            # Detect whether model.py actually honored _ergo_router_experts (v2) vs expanded to n_phys (v1)
            self._ergo_used_logical_router = bool(self.gate_kernel.shape[0] == orig_ne)
        else:
            orig_moe_init(self, vllm_config, config, prefix, sequence_parallel=sequence_parallel)
            self._ergo_used_logical_router = False
        self._ergo_layer_id = lid

    def _attach_hotrep(self, experts_obj) -> None:
        lid = getattr(self, "_ergo_layer_id", -1)
        if hotrep_data is None or experts_obj is None or not (1 <= lid <= 63):
            return
        dev = self.gate_kernel.device
        n_phys = int(hotrep_data["n_physical"])
        per_rank = int(hotrep_data["per_rank"])
        hp = hotrep_data["hot_prim"][lid].to(device=dev, dtype=torch.int32).contiguous()
        ha1 = hotrep_data["hot_alt"][lid].to(device=dev, dtype=torch.int32).contiguous()
        if "hot_alt2" in hotrep_data and getattr(self, "_ergo_used_logical_router", False):
            ha2 = hotrep_data["hot_alt2"][lid].to(device=dev, dtype=torch.int32).contiguous()
            l2p_cpu = hotrep_data["logical_to_prim"][lid].to(dtype=torch.int32)
            l2p = l2p_cpu.to(device=dev).contiguous()
            p2l_cpu = hotrep_data["phys_to_logical"][lid].tolist()
            hp_cpu = hotrep_data["hot_prim"][lid].tolist()
            ha1_cpu = hotrep_data["hot_alt"][lid].tolist()
            ha2_cpu = hotrep_data["hot_alt2"][lid].tolist()
            # Build [256, 6] lcm(1,2,3)=6 prefill cycle table: cold=[p]*6, 2-way=[p,a1]*3, 3-way=[p,a1,a2]*2
            cyc = torch.empty((256, 6), dtype=torch.int32)
            for log_e in range(256):
                p_s = int(l2p_cpu[log_e].item())
                cyc[log_e] = p_s
            for ps, a1s, a2s in zip(hp_cpu, ha1_cpu, ha2_cpu):
                if ps < 0:
                    continue
                log_e = int(p2l_cpu[ps])
                if a2s != a1s:
                    cyc[log_e] = torch.tensor([ps, a1s, a2s, ps, a1s, a2s], dtype=torch.int32)
                else:
                    cyc[log_e] = torch.tensor([ps, a1s, ps, a1s, ps, a1s], dtype=torch.int32)
            log_cycle = cyc.reshape(-1).to(device=dev).contiguous()
            experts_obj._ergo_hotrep_v2 = (l2p, hp, ha1, ha2, log_cycle, per_rank, n_phys)
        else:
            alt_map = torch.arange(n_phys, device=dev, dtype=torch.int32)
            alt_map[hp.long()] = ha1
            experts_obj._ergo_hotrep = (hp, ha1, alt_map, per_rank, n_phys)

    def process_weights_after_loading(self) -> None:
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingExpertsBase

        if not isinstance(self.experts, ergo_model_module.DeepGemmMegaMoEExperts):
            quant_method = self.experts.routed_experts.quant_method
            moe_kernel = getattr(quant_method, "moe_kernel", None)
            experts = None if moe_kernel is None else moe_kernel.fused_experts
            if isinstance(experts, HummingExpertsBase):
                if hasattr(self, "_ensure_parallel_moe_ready"):
                    self._ensure_parallel_moe_ready()
                experts.post_gemm2_hook = self._finalize_routes
                _attach_hotrep(self, experts)
                return
        orig_post(self)
        quant_routed = getattr(self.experts, "routed_experts", None)
        if quant_routed is not None:
            mk = getattr(quant_routed.quant_method, "moe_kernel", None)
            ex = getattr(mk, "fused_experts", None) if mk is not None else None
            _attach_hotrep(self, ex)
            if no_emul and ex is not None and hasattr(ex, "emulate_mxfp8_activations"):
                ex.emulate_mxfp8_activations = False

    cls.__init__ = __init__
    cls.process_weights_after_loading = process_weights_after_loading

    if hotrep_data is not None:
        orig_load_weights = causal_cls.load_weights
        _hr_ckpt_re = re.compile(
            r"^layers\.(\d+)\.feed_forward\.(up_proj|up_proj_scale|down_proj|down_proj_scale|expert_output_norm\.scale|gate_kernel|router_bias)$"
        )

        def load_weights(self, weights):
            if getattr(self, "num_redundant_experts", 0) > 0:
                return orig_load_weights(self, weights)
            n_phys = int(hotrep_data["n_physical"])
            p2l_all = hotrep_data["phys_to_logical"]
            isp_all = hotrep_data["is_primary"]
            first_moe = self._first_moe()
            keep_logical_router = bool(first_moe is not None and getattr(first_moe, "_ergo_used_logical_router", False))

            def _transform():
                for ckpt_name, w in weights:
                    m = _hr_ckpt_re.match(ckpt_name)
                    if m is not None:
                        lid = int(m.group(1))
                        leaf = m.group(2)
                        if 1 <= lid <= 63:
                            p2l = p2l_all[lid]
                            isp = isp_all[lid]
                            if leaf in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"):
                                w = w[p2l].contiguous()
                            elif leaf == "gate_kernel" and not keep_logical_router:
                                g = torch.zeros((w.shape[0], n_phys), dtype=w.dtype, device=w.device)
                                g[:, isp] = w[:, p2l[isp]]
                                w = g
                            elif leaf == "router_bias" and not keep_logical_router:
                                b = torch.full((n_phys,), -1e9, dtype=w.dtype, device=w.device)
                                b[isp] = w[p2l[isp]]
                                w = b
                    yield ckpt_name, w

            return orig_load_weights(self, _transform())

        causal_cls.load_weights = load_weights
