#!/usr/bin/env python3
"""ergo-r15-stream-overlap-bench_v1.py — Standalone GB10 SM121a microbenchmark for Ergo MoE 2-stream overlap and zero-cat buffer.

Tests real Ergo Layer-1 weights (HummingGroupedExperts MXFP4xMXFP8 + MarlinNvFp4 shared_up/down + E=256 fused_topk_bias)
across 63 simulated MoE layers inside CUDA Graph AND torch.compile(Inductor) + CUDA Graph:
  - Mode A (v2 sequential): shared_up -> relu2 -> shared_down -> gate mm -> experts -> torch.cat((routed, shared), dim=0)
  - Mode B (1-stream zero-cat): writes routed & shared into pre-allocated both_buf[:2*M] without torch.cat
  - Mode C (2-stream fork-join + Triton relu2 + zero-cat): forks s_shared before gate mm, overlaps MarlinNvFp4 shared expert
    with gate mm + 1-block fused_topk_bias + Humming prepare/dispatch, joins before AllReduce.
"""
from __future__ import annotations

import json
import os
import struct
import time
import torch
import torch.nn.functional as F


def load_ergo_layer1_slice(model_dir: str, num_local: int = 36):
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
        "gate": read_tensor(f"{pfx}.gate_kernel"),      # [8192, 256]
        "bias": read_tensor(f"{pfx}.router_bias"),      # [256]
        "sh_up": read_tensor(f"{pfx}.shared_up_proj")[:, :1024].t().contiguous(),   # [1024, 8192]
        "sh_dn": read_tensor(f"{pfx}.shared_down_proj")[:1024, :].t().contiguous(), # [8192, 1024]
    }


def main() -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(29620 + (os.getpid() % 200))
    os.environ["VLLM_HUMMING_INPUT_QUANT_CONFIG"] = '{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32}'
    os.environ["VLLM_HUMMING_MOE_GEMM_TYPE"] = "grouped"
    os.environ["ERGO_FAST_FINALIZE"] = "1"

    import fast_moe
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe
    from vllm.triton_utils import tl, triton

    fast_moe.install_humming(fused_humming_moe)

    @triton.jit
    def _fused_relu2_bf16_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        v = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        tl.store(y_ptr + offs, (v * v).to(tl.bfloat16), mask=m)

    def fused_relu2(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        n = x.numel()
        BLOCK = 1024
        _fused_relu2_bf16_kernel[((n + BLOCK - 1) // BLOCK,)](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out

    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
    from vllm.model_executor.layers.quantization.online.nvfp4 import Nvfp4WeightOnlyOnlineLinearMethod
    from vllm.utils.torch_utils import direct_register_custom_op, set_default_torch_dtype

    vcfg = EngineArgs(
        model="/var/tmp/models/Ergo",
        tokenizer="/var/tmp/models/Ergo",
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=4096,
        quantization="mxfp4",
        moe_backend="humming",
        hf_overrides={"num_experts": 36},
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

        def patched_pwal(self):
            quant_method = self.experts.routed_experts.quant_method
            moe_kernel = getattr(quant_method, "moe_kernel", None)
            experts = None if moe_kernel is None else moe_kernel.fused_experts
            if isinstance(experts, HummingExpertsBase):
                experts.post_gemm2_hook = self._finalize_routes

        em.ErgoMoEFeedForward.process_weights_after_loading = patched_pwal

        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            ffn = em.ErgoMoEFeedForward(vcfg, mcfg.hf_config, prefix="layers.1.feed_forward")

        raw = load_ergo_layer1_slice("/var/tmp/models/Ergo", 36)
        rexp = ffn.experts.routed_experts
        rexp.w13_weight.data.copy_(raw["w1"])
        rexp.w13_weight_scale.data.copy_(raw["w1_s"])
        rexp.w2_weight.data.copy_(raw["w2"])
        rexp.w2_weight_scale.data.copy_(raw["w2_s"])
        rexp.expert_output_norm_scale.data.copy_(raw["norm_s"].float())
        gate_t = raw["gate"].to(torch.bfloat16).contiguous()  # [8192, 256]
        bias_f = raw["bias"].to(torch.float32).contiguous()   # [256]

        # Build MarlinNvFp4 shared_up & shared_down (TP=8 shard: 8192 -> 1024 -> 8192)
        class DummyLinear(torch.nn.Module):
            tp_size = 1
            params_dtype = torch.bfloat16

        sh_up_l, sh_dn_l = DummyLinear(), DummyLinear()
        m_up, m_dn = Nvfp4WeightOnlyOnlineLinearMethod(), Nvfp4WeightOnlyOnlineLinearMethod()
        m_up.create_weights(sh_up_l, 8192, [1024], 8192, 1024, torch.bfloat16)
        m_dn.create_weights(sh_dn_l, 1024, [8192], 1024, 8192, torch.bfloat16)
        sh_up_l, sh_dn_l = sh_up_l.to_empty(device="cuda"), sh_dn_l.to_empty(device="cuda")
        sh_up_l.weight.data.copy_(raw["sh_up"].to(torch.bfloat16))
        sh_dn_l.weight.data.copy_(raw["sh_dn"].to(torch.bfloat16))
        m_up.process_weights_after_loading(sh_up_l)
        m_dn.process_weights_after_loading(sh_dn_l)
        del raw

        with set_default_torch_dtype(torch.bfloat16):
            rexp.quant_method.process_weights_after_loading(rexp)
            ffn.process_weights_after_loading()

        # Map 256 logical experts to 36 local slots (~1/8 hit rate -> ~4-6 active local routes at M=6, realistic TP8 EP8!)
        emap256 = torch.full((256,), -1, dtype=torch.int32, device="cuda")
        emap256[torch.arange(0, 256, 7)[:36]] = torch.arange(36, dtype=torch.int32, device="cuda")

        mk = rexp.quant_method.moe_kernel
        hum_ex = mk.fused_experts
        w1_p, w2_p = rexp.w13_weight, rexp.w2_weight
        ws13 = torch.empty((256 * 8, 2048), dtype=torch.bfloat16, device="cuda")
        ws2 = torch.empty((256 * 8, 8192), dtype=torch.bfloat16, device="cuda")

        both_buf = torch.empty((256, 8192), dtype=torch.bfloat16, device="cuda")
        act_buf = torch.empty((128, 1024), dtype=torch.bfloat16, device="cuda")
        s_shared = torch.cuda.Stream()
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()

        moe_act = MoEActivation.from_str("relu2_no_mul")

        def run_routed_into(x_in: torch.Tensor, out_slice: torch.Tensor) -> None:
            rlogits = torch.mm(x_in, gate_t, out_dtype=torch.float32)
            tw, tids = fused_topk_bias(
                hidden_states=rlogits,
                gating_output=rlogits,
                scoring_func="sigmoid",
                e_score_correction_bias=bias_f,
                topk=8,
                renormalize=True,
                routed_scaling_factor=2.5,
            )
            hum_ex.apply(
                out_slice, x_in, w1_p, w2_p, tw, tids, moe_act,
                256, emap256, None, None, ws13, ws2, None, False,
            )

        def mode_a_seq(x_in: torch.Tensor) -> torch.Tensor:
            M = x_in.shape[0]
            u = m_up.apply(sh_up_l, x_in)
            a = F.relu(u.float()).square().to(torch.bfloat16)
            sh = m_dn.apply(sh_dn_l, a)
            rt = torch.empty((M, 8192), dtype=torch.bfloat16, device="cuda")
            run_routed_into(x_in, rt)
            return torch.cat((rt, sh), dim=0)

        def mode_b_zerocat(x_in: torch.Tensor) -> torch.Tensor:
            M = x_in.shape[0]
            b = both_buf[: 2 * M]
            u = m_up.apply(sh_up_l, x_in)
            a = fused_relu2(u, act_buf[:M])
            sh = m_dn.apply(sh_dn_l, a)
            b[M : 2 * M].copy_(sh)
            run_routed_into(x_in, b[:M])
            return b

        def mode_c_2stream(x_in: torch.Tensor) -> torch.Tensor:
            M = x_in.shape[0]
            b = both_buf[: 2 * M]
            s_main = torch.cuda.current_stream()
            ev_fork.record(s_main)
            with torch.cuda.stream(s_shared):
                s_shared.wait_event(ev_fork)
                u = m_up.apply(sh_up_l, x_in)
                a = fused_relu2(u, act_buf[:M])
                sh = m_dn.apply(sh_dn_l, a)
                b[M : 2 * M].copy_(sh)
                ev_join.record(s_shared)
            run_routed_into(x_in, b[:M])
            s_main.wait_event(ev_join)
            return b

        # Also register Mode C as custom op and wrap inside torch.compile!
        def _test_2stream_op(x: torch.Tensor) -> torch.Tensor:
            return mode_c_2stream(x).clone()

        def _test_2stream_fake(x: torch.Tensor) -> torch.Tensor:
            return torch.empty((2 * x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)

        direct_register_custom_op(
            op_name="ergo_test_2stream_moe",
            op_func=_test_2stream_op,
            fake_impl=_test_2stream_fake,
        )

        @torch.compile
        def compiled_block(x_in: torch.Tensor) -> torch.Tensor:
            y = F.rms_norm(x_in.float(), (8192,), None, 1e-6).to(torch.bfloat16)
            both = torch.ops.vllm.ergo_test_2stream_moe(y)
            M = x_in.shape[0]
            return both[:M] + both[M:]

        results = {}
        with set_forward_context(None, vcfg):
            for M in (5, 6, 16, 48):
                torch.manual_seed(42 + M)
                x = torch.randn((M, 8192), dtype=torch.bfloat16, device="cuda") * 0.25
                ref = mode_a_seq(x).clone()
                out_b = mode_b_zerocat(x).clone()
                out_c = mode_c_2stream(x).clone()
                torch.cuda.synchronize()
                diff_b = (ref.float() - out_b.float()).abs().max().item()
                diff_c = (ref.float() - out_c.float()).abs().max().item()
                diff_bc = (out_b.float() - out_c.float()).abs().max().item()
                assert diff_b < 0.25, f"Mode B diff={diff_b}"
                assert diff_c < 0.25, f"Mode C diff={diff_c}"

                row = {"max_diff_b": diff_b, "max_diff_c": diff_c, "max_diff_bc": diff_bc}
                for name, fn in (("A_seq_cat", mode_a_seq), ("B_1stream_zerocat", mode_b_zerocat), ("C_2stream_overlap", mode_c_2stream)):
                    s_cap = torch.cuda.Stream()
                    with torch.cuda.stream(s_cap):
                        for _ in range(5):
                            fn(x)
                    torch.cuda.synchronize()
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg, stream=s_cap):
                        for _ in range(63):
                            fn(x)
                    for _ in range(25):
                        cg.replay()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(200):
                        cg.replay()
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) * 1000.0 / 200.0
                    row[f"{name}_63L_ms"] = round(ms, 3)
                row["gain_C_vs_A_ms"] = round(row["A_seq_cat_63L_ms"] - row["C_2stream_overlap_63L_ms"], 3)
                row["gain_C_vs_B_ms"] = round(row["B_1stream_zerocat_63L_ms"] - row["C_2stream_overlap_63L_ms"], 3)
                results[f"M{M}"] = row

            # Verify torch.compile + CUDAGraph capture of custom op Mode C!
            x6 = torch.randn((6, 8192), dtype=torch.bfloat16, device="cuda") * 0.25
            y_eager = compiled_block(x6).clone()
            s_comp = torch.cuda.Stream()
            with torch.cuda.stream(s_comp):
                for _ in range(3):
                    compiled_block(x6)
            torch.cuda.synchronize()
            cg_comp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg_comp, stream=s_comp):
                y_cg = compiled_block(x6)
            cg_comp.replay()
            torch.cuda.synchronize()
            comp_diff = (y_eager.float() - y_cg.float()).abs().max().item()
            results["torch_compile_plus_cudagraph_max_diff"] = comp_diff

        print("STREAM_OVERLAP_BENCH_JSON")
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
