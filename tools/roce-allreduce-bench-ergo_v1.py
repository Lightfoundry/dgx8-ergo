#!/usr/bin/env python3
"""roce-allreduce-bench-ergo_v1.py — Measure 8-node b12x.comm.roce (RoCEnante) 1-shot RDMA AllReduce/AllGather accuracy, CUDA Graph capture, and latency using Gloo bootstrap."""
import os
import time
import torch
import torch.distributed as dist

from b12x.comm import roce
from b12x.comm.roce import _allgather_cute
from b12x.comm.roce._oneshot_cute import get_launcher
from b12x.comm.roce._preparation import _PreparedRoce
from b12x.comm.roce.roce_oneshot import _DTYPE_NAMES

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(0)
device = torch.device("cuda", 0)

dist.init_process_group("gloo", rank=rank, world_size=world)

runtime = roce.AllReduce.from_exchange_group(
    exchange_group=dist.group.WORLD,
    device=device,
    max_size=2 * 1024 * 1024,
    max_gather_bytes=4 * 1024 * 1024,
)
common = (
    runtime.world_size,
    runtime.rank,
    int(runtime._threads),
    int(runtime._layout.slots),
    int(runtime._layout.flag_stride),
    int(runtime.rail_count),
    0,
)
dtypes = (torch.bfloat16, torch.float16, torch.float32)
reduce_launchers = {dt: get_launcher(_DTYPE_NAMES[dt], *common) for dt in dtypes}
gather_launcher = _allgather_cute.get_launcher(*common)
runtime._prepare_resources(dtypes, padded_gather=True)
prepared = _PreparedRoce(runtime, reduce_launchers, gather_launcher)

if rank == 0:
    print(f"RoCEnante ready: world={runtime.world_size} hcas={runtime.hca_names} rails={runtime.rail_count}", flush=True)

# 1. Numerical verification against CPU fp32 Gloo reference
for dt, tol in ((torch.bfloat16, 2e-2), (torch.float32, 1e-5)):
    torch.manual_seed(100 + rank)
    x_cpu = torch.randn((6, 16384), dtype=torch.float32) * 0.1 + (rank + 1) * 0.05
    x = x_cpu.to(device=device, dtype=dt)
    ref = x.cpu().float()
    dist.all_reduce(ref)
    got = runtime._run_prepared_all_reduce(x, prepared=prepared)
    torch.cuda.synchronize()
    diff = (got.cpu().float() - ref).abs().max().item()
    if rank == 0:
        print(f"verify allreduce {dt}: max_diff={diff:.3e}", flush=True)
    assert diff <= tol, f"AllReduce mismatch {diff} > {tol}"

xg = (torch.arange(6 * 4096, device=device, dtype=torch.bfloat16).view(6, 4096) * 0.001 + rank)
g_got = runtime._run_prepared_all_gather(xg, prepared=prepared, dim=0)
ref_list = [torch.empty_like(xg.cpu()) for _ in range(world)]
dist.all_gather(ref_list, xg.cpu())
g_ref = torch.cat(ref_list, dim=0)
torch.cuda.synchronize()
g_diff = (g_got.cpu().float() - g_ref.float()).abs().max().item()
if rank == 0:
    print(f"verify allgather bf16 dim0: shape={tuple(g_got.shape)} max_diff={g_diff:.3e}", flush=True)
assert g_diff == 0.0, f"AllGather mismatch {g_diff}"

# 2. CUDA Graph replay latency benchmark
def bench_roce_graph(shape, dt, iters=500):
    x = torch.ones(shape, dtype=dt, device=device)
    out = torch.empty_like(x)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(10):
            runtime._run_prepared_all_reduce(x, prepared=prepared, out=out)
    g = torch.cuda.CUDAGraph()
    with runtime.capture(stream=s), torch.cuda.graph(g, stream=s):
        runtime._run_prepared_all_reduce(x, prepared=prepared, out=out)
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def bench_roce_gather_graph(shape, dt, dim=0, iters=500):
    x = torch.ones(shape, dtype=dt, device=device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(10):
            out = runtime._run_prepared_all_gather(x, prepared=prepared, dim=dim)
    g = torch.cuda.CUDAGraph()
    with runtime.capture(stream=s), torch.cuda.graph(g, stream=s):
        runtime._run_prepared_all_gather(x, prepared=prepared, dim=dim, out=out)
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

for shape, dt, label in (
    ((8,), torch.float32, "verify_cap sync (32B)"),
    ((1, 8192), torch.bfloat16, "M=1 hidden (16KB)"),
    ((6, 8192), torch.bfloat16, "attn_wo K=5 (98KB)"),
    ((6, 16384), torch.bfloat16, "merged_moe K=5 (197KB)"),
    ((3, 16384), torch.bfloat16, "merged_moe K=2 (98KB)"),
    ((48, 8192), torch.bfloat16, "tp_experts K=5 (786KB)"),
):
    us_roce = bench_roce_graph(shape, dt)
    if rank == 0:
        print(f"AllReduce {label:26s} | RoCE_graph: {us_roce:6.1f} us", flush=True)

for shape, dim, label in (
    ((6, 32768), -1, "lm_head gather K=5 (393KB/rk)"),
    ((5, 32768), -1, "dspark head gather K=5 (328KB/rk)"),
):
    if runtime.should_all_gather(torch.ones(shape, dtype=torch.bfloat16, device=device), dim):
        us_g = bench_roce_gather_graph(shape, torch.bfloat16, dim=dim)
        if rank == 0:
            print(f"AllGather {label:26s} | RoCE_graph: {us_g:6.1f} us", flush=True)
    elif rank == 0:
        print(f"AllGather {label:26s} | should_all_gather=False", flush=True)

runtime.close()
