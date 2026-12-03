#!/usr/bin/env python3
"""Print the shell commands that start one rank of the r22 Ergo stack.

Usage: python3 scripts/render-command.py configs/node.local.json [--config configs/r22.json]

This only PRINTS commands. It does not run Docker, check your fabric,
coordinate the eight nodes, or supervise failures. Review the output,
then run it on that node. Start rank 7 first and rank 0 last.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

IN_PATCH = "/var/tmp/ergo-patches"  # in-container paths, identical to the measured run
IN_MODEL_PY = "/usr/local/lib/python3.14/dist-packages/vllm/models/ergo/model.py"


def jesc(obj) -> str:
    """Compact JSON with double quotes escaped for use inside a double-quoted bash -c string."""
    return json.dumps(obj, separators=(",", ":")).replace('"', '\\"')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("node")
    ap.add_argument("--config", default=str(pathlib.Path(__file__).resolve().parent.parent / "configs" / "r22.json"))
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    node = json.load(open(a.node))

    for k in ("fabric_ip", "master_ip", "roce_hcas", "bootstrap_ifname"):
        if "REPLACE" in str(node[k]) or str(node[k]).startswith("192.0.2."):
            print(f"refusing: node config field '{k}' still holds the placeholder value", file=sys.stderr)
            return 2
    rank = int(node["rank"])
    if not 0 <= rank < cfg["nodes"]:
        print("refusing: rank out of range", file=sys.stderr)
        return 2

    name = node.get("container_name") or f"vllm_ergo_{cfg['name']}"
    image = node.get("image") or cfg["image"]
    repo = node["repo_dir"].rstrip("/")
    live = node["live_dir"].rstrip("/")
    d, s = cfg["docker"], cfg["serve"]

    env = {"VLLM_HOST_IP": node["fabric_ip"]}
    env.update(cfg["base_env"])
    env.update({
        "NCCL_IB_HCA": node["roce_hcas"],
        "NCCL_IB_GID_INDEX": str(node["roce_gid_index"]),
        "NCCL_SOCKET_IFNAME": node["bootstrap_ifname"],
        "GLOO_SOCKET_IFNAME": node["bootstrap_ifname"],
    })
    env.update(cfg["model_patch_env"])
    env["PYTHONPATH"] = f"{IN_PATCH}/opt-v1"
    env.update(cfg["ergo_opt_env"])
    hum = cfg["humming"]
    env["VLLM_HUMMING_MOE_GEMM_TYPE"] = hum["VLLM_HUMMING_MOE_GEMM_TYPE"]

    mounts = [
        f"{node['model_dir']}:/var/tmp/models/Ergo:ro",
        f"{node['drafter_dir']}:/var/tmp/models/Ergo-dspark:ro",
        f"{node['cache_dir']}:/root/.cache",
        f"{repo}/patches/vllm/models/ergo/model.py:{IN_MODEL_PY}:ro",
        f"{repo}/patches/ergo_opt:{IN_PATCH}/opt-v1:ro",
        f"{live}:{IN_PATCH}/live",
    ]

    spec = dict(s["speculative_config"])
    spec["model"] = "/var/tmp/models/Ergo-dspark"
    serve = [
        "exec vllm serve /var/tmp/models/Ergo",
        f"--served-model-name {cfg['served_model_name']} --host {cfg['bind_host']} --port {cfg['port']}",
        f"--max-model-len {s['max_model_len']}",
        "--override-generation-config '{\\\"max_new_tokens\\\": %d}'" % s["max_new_tokens"],
        "--enable-prefix-caching --async-scheduling",
        f"--enable-expert-parallel --all2all-backend {s['all2all_backend']}" if s["expert_parallel"] else "",
        f"--tensor-parallel-size {s['tensor_parallel_size']} --moe-backend {s['moe_backend']} --attention-backend {s['attention_backend']}",
        f"--max-num-seqs {s['max_num_seqs']} --gpu-memory-utilization {s['gpu_memory_utilization']}",
        f"--kv-cache-memory-bytes {s['kv_cache_memory_bytes']} --max-num-batched-tokens {s['max_num_batched_tokens']}",
        f"--quantization-config '{jesc(s['quantization_config'])}'",
        "--enable-auto-tool-choice --tool-call-parser ergo --tool-strict-level function --reasoning-parser ergo",
        f"--distributed-executor-backend mp --nnodes {cfg['nodes']} --node-rank {rank}",
        f"--master-addr {node['master_ip']} --master-port {cfg['master_port']}",
        f"--speculative-config '{jesc(spec)}' --draft-kv-pool",
        "--headless" if rank > 0 else "",
    ]

    lines = []
    if node.get("pre_command"):
        lines.append(node["pre_command"])
    lines.append(f"mkdir -p {node['cache_dir']} {live}")
    lines.append(f"test -f {live}/verify_cap_live.json || cp {repo}/configs/verify_cap_live.json {live}/")
    lines.append(f"test -f {live}/expert_hotrep_32_v2.pt || cp {repo}/configs/hotrep/*.pt {live}/")
    lines.append(
        f"NAME={name} THRESH_MB={d['memwatch_threshold_mb']} nohup setsid bash {repo}/scripts/memwatch-selfkill.sh"
        f" > /var/tmp/memwatch-{name}.log 2>&1 < /dev/null &"
    )
    run = [
        f"docker run -d --name {name} --restart no --network host --ipc host --shm-size {d['shm_size']} --gpus all",
        f"--memory {d['memory']} --memory-swap {d['memory_swap']}",
        "--cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 --ulimit core=0",
        "--device /dev/infiniband:/dev/infiniband",
        " ".join(f"-v {m}" for m in mounts),
        " ".join(f"-e {k}={v}" for k, v in env.items()),
        "-e VLLM_HUMMING_INPUT_QUANT_CONFIG='%s'" % json.dumps(hum["VLLM_HUMMING_INPUT_QUANT_CONFIG"], separators=(",", ":")),
        f"--entrypoint /bin/bash {image} -c \"{' '.join(x for x in serve if x)}\"",
    ]
    lines.append(" \\\n ".join(run))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
