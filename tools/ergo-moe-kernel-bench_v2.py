#!/usr/bin/env python3
"""ergo-moe-kernel-bench_v2.py — Standalone GB10 SM121a MoE kernel benchmark and accuracy check on real Ergo layer-1 weights.
Compares Marlin vs Humming grouped/indexed variants under set_forward_context.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import torch


def load_ergo_layer1_slice(model_dir: str, num_local: int = 32):
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path, "r") as f:
        wmap = json.load(f)["weight_map"]

    def read_tensor(key: str, slice_e: int | None = None) -> torch.Tensor:
        fn = os.path.join(model_dir, wmap[key])
        with open(fn, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            meta = hdr[key]
            start, end = meta["data_offsets"]
            shape = meta["shape"]
            dt_map = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
            dt = dt_map[meta["dtype"]]
            if slice_e is not None:
                row_bytes = (end - start) // shape[0]
                f.seek(8 + hlen + start)
                buf = f.read(row_bytes * slice_e)
                return torch.frombuffer(bytearray(buf), dtype=dt).view(slice_e, *shape[1:]).cuda()
            f.seek(8 + hlen + start)
            buf = f.read(end - start)
            return torch.frombuffer(bytearray(buf), dtype=dt).view(*shape).cuda()

    pfx = "layers.1.feed_forward"
    return {
        "w1": read_tensor(f"{pfx}.up_proj", num_local),
        "w1_s": read_tensor(f"{pfx}.up_proj_scale", num_local),
        "w2": read_tensor(f"{pfx}.down_proj", num_local),
        "w2_s": read_tensor(f"{pfx}.down_proj_scale", num_local),
        "norm_s": read_tensor(f"{pfx}.expert_output_norm.scale", num_local),
    }


def main():
    mode = sys.argv[1]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(29610 + (os.getpid() % 200))

    if mode in ("humming_fp8", "humming_grp_fp8"):
        os.environ["VLLM_HUMMING_INPUT_QUANT_CONFIG"] = '{"dtype":"float8e4m3","scale_dtype":"float32","group_size":0}'
    elif mode in ("humming_mxfp8", "humming_grp_mxfp8"):
        os.environ["VLLM_HUMMING_INPUT_QUANT_CONFIG"] = '{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32}'
    elif mode in ("humming_mxfp4", "humming_grp_mxfp4"):
        os.environ["VLLM_HUMMING_INPUT_QUANT_CONFIG"] = '{"dtype":"float4e2m1","scale_dtype":"float8e8m0","group_size":32}'
    if mode.startswith("humming_grp"):
        os.environ["VLLM_HUMMING_MOE_GEMM_TYPE"] = "grouped"
    elif mode.startswith("humming_"):
        os.environ["VLLM_HUMMING_MOE_GEMM_TYPE"] = "indexed"

    import fast_moe
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe, fused_humming_moe

    fast_moe.install_marlin(marlin_moe)

    orig_idx_apply = fused_humming_moe.HummingIndexedExperts.apply

    def hum_idx_apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        hook = getattr(self, "post_gemm2_hook", None)
        owner = getattr(hook, "__self__", None) if hook is not None else None
        if owner is None:
            return orig_idx_apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input)
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        buffers = self.prepare_buffers(workspace13, workspace2, topk_ids.size(0), topk_ids.size(1), activation)
        buffers["output"] = output
        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(topk_ids=topk_ids, expert_map=expert_map, expert_tokens_meta=expert_tokens_meta)
        inputs, input_scale, input_scale_2 = self.process_input("w13", inputs=hidden_states, input_scale=a1q_scale, quanted_input=buffers.get("quanted_gate_up_input", None))
        self.humming_forward("w13", inputs=inputs, weight=w1, input_scale=input_scale, input_scale_2=input_scale_2, outputs=buffers["gate_up_output"], **moe_kwargs1)
        inputs, input_scale, input_scale_2 = self.process_input("w2", inputs=buffers["gate_up_output"], quanted_input=buffers["quanted_down_input"], activation=activation, scatter_idx=scatter_idx)
        down_out = buffers["down_output"].view(-1, hidden_states.size(-1))
        self.humming_forward("w2", inputs=inputs, weight=w2, input_scale=input_scale, input_scale_2=input_scale_2, outputs=down_out, **moe_kwargs2)
        routed_experts = owner.experts.routed_experts
        fast_moe.direct_expert_rmsnorm_weighted_sum(down_out, topk_weights, topk_ids, routed_experts.expert_output_norm_scale, expert_map, owner.eps, output)

    fused_humming_moe.HummingIndexedExperts.apply = hum_idx_apply

    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.utils.torch_utils import set_default_torch_dtype

    backend_name = "humming" if mode.startswith("humming") else "marlin"
    vcfg = EngineArgs(
        model="/var/tmp/models/Ergo",
        tokenizer="/var/tmp/models/Ergo",
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=4096,
        quantization="mxfp4",
        moe_backend=backend_name,
        hf_overrides={"num_experts": 32},
        max_num_batched_tokens=256,
        max_num_seqs=8,
        gpu_memory_utilization=0.3,
    ).create_engine_config()
    mcfg = vcfg.model_config

    with set_current_vllm_config(vcfg):
        init_distributed_environment(1, 0, f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}", 0, "nccl")
        initialize_model_parallel(1, 1)
        import vllm.models.ergo.model as em
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingExpertsBase

        orig_pwal = em.ErgoMoEFeedForward.process_weights_after_loading

        def patched_pwal(self):
            quant_method = self.experts.routed_experts.quant_method
            moe_kernel = getattr(quant_method, "moe_kernel", None)
            experts = None if moe_kernel is None else moe_kernel.fused_experts
            if isinstance(experts, HummingExpertsBase):
                experts.post_gemm2_hook = self._finalize_routes
                return
            orig_pwal(self)
            if mode == "marlin_noemul" and hasattr(experts, "emulate_mxfp8_activations"):
                experts.emulate_mxfp8_activations = False

        em.ErgoMoEFeedForward.process_weights_after_loading = patched_pwal

        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            ffn = em.ErgoMoEFeedForward(vcfg, mcfg.hf_config, prefix="layers.1.feed_forward")

        raw = load_ergo_layer1_slice("/var/tmp/models/Ergo", 32)
        rexp = ffn.experts.routed_experts
        rexp.w13_weight.data.copy_(raw["w1"])
        rexp.w13_weight_scale.data.copy_(raw["w1_s"])
        rexp.w2_weight.data.copy_(raw["w2"])
        rexp.w2_weight_scale.data.copy_(raw["w2_s"])
        rexp.expert_output_norm_scale.data.copy_(raw["norm_s"].float())
        del raw
        with set_default_torch_dtype(torch.bfloat16):
            rexp.quant_method.process_weights_after_loading(rexp)
            ffn.process_weights_after_loading()

        torch.manual_seed(1234)
        results = {"mode": mode}
        with set_forward_context(None, vcfg):
            for tag, M, uniq_e in [("M6_avg4e", 6, 4), ("M6_max7e", 6, 7), ("M3_avg2e", 3, 2), ("M3_max5e", 3, 5)]:
                x = torch.randn(M, 8192, device="cuda", dtype=torch.bfloat16) * 0.2
                emap = torch.arange(32, dtype=torch.int32, device="cuda")
                tids = torch.full((M, 8), -1, dtype=torch.int32, device="cuda")
                for e_i in range(uniq_e):
                    tids[e_i % M, e_i // M] = e_i
                tw = torch.full((M, 8), 0.125, dtype=torch.float32, device="cuda")
                out = torch.zeros(M, 8192, device="cuda", dtype=torch.bfloat16)

                mk_obj = rexp.quant_method.moe_kernel
                fexp = mk_obj.fused_experts
                act_enum = MoEActivation.RELU2_NO_MUL
                ws1_shape, ws2_shape, _ = fexp.workspace_shapes(M, 4096, 8192, 8, 32, 32, None, act_enum)
                ws1 = torch.zeros(ws1_shape, dtype=torch.bfloat16, device="cuda")
                ws2 = torch.zeros(ws2_shape, dtype=torch.bfloat16, device="cuda")

                def step_fn():
                    fexp.apply(
                        output=out,
                        hidden_states=x,
                        w1=rexp.w13_weight,
                        w2=rexp.w2_weight,
                        topk_weights=tw,
                        topk_ids=tids,
                        activation=act_enum,
                        global_num_experts=32,
                        expert_map=emap,
                        a1q_scale=None,
                        a2_scale=None,
                        workspace13=ws1,
                        workspace2=ws2,
                        expert_tokens_meta=None,
                        apply_router_weight_on_input=False,
                    )

                for _ in range(5):
                    step_fn()
                torch.cuda.synchronize()
                ref_out = out.float().clone()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    step_fn()
                for _ in range(20):
                    g.replay()
                torch.cuda.synchronize()
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                iters = 200
                s_ev.record()
                for _ in range(iters):
                    g.replay()
                e_ev.record()
                torch.cuda.synchronize()
                us = s_ev.elapsed_time(e_ev) * 1000.0 / iters
                results[tag] = {"us": round(us, 1), "ms_63layers": round(us * 63 / 1000.0, 2)}
                if tag == "M6_max7e":
                    torch.save(ref_out.cpu(), f"/tmp/ergo_moe_out_{mode}.pt")

        if mode != "marlin_emul" and os.path.exists("/tmp/ergo_moe_out_marlin_emul.pt"):
            base_t = torch.load("/tmp/ergo_moe_out_marlin_emul.pt")
            cur_t = torch.load(f"/tmp/ergo_moe_out_{mode}.pt")
            cos = torch.nn.functional.cosine_similarity(base_t.flatten(), cur_t.flatten(), dim=0).item()
            rel_l2 = ((base_t - cur_t).norm() / base_t.norm()).item()
            results["vs_marlin_emul"] = {"cos": round(cos, 6), "rel_l2": round(rel_l2, 5)}
        print("BENCH_RESULT:", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
