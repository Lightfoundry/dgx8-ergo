# Serving recipe — Ergo `r22` on 8 × DGX Spark

Everything here describes the stack we measured on December 3, 2026. Values that depend on your site (addresses, device names, paths) live in `configs/node.local.json`; everything else is in `configs/r22.json`.

## 1. Hardware and topology

- Eight DGX Spark (GB10, 128 GB unified memory, compute capability 12.1).
- Both ConnectX-7 ports of every node on a switched RoCE fabric. One IPv4 fabric address per node is used for bootstrap; both HCA ports carry RDMA traffic.
- Rank 0 is the API node. Ranks 1–7 run headless. All eight ranks hold a full local copy of the model and the drafter.
- Layout: tensor parallel 8 for attention and dense layers, expert parallel for the 256 routed experts (32 logical experts per rank, 36 physical slots per rank after replication).

## 2. Pins

See `versions.lock.json`. The three pins that matter:

| Item | Pin |
|---|---|
| Image | `vllm/vllm-openai@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b` (tag `amazon-fmr-ergo`, arm64) |
| Model | `Amazon-FMR/Ergo` @ `5700ec7df58ec686f71aff5705e640c03aa530f9` |
| Drafter | `Amazon-FMR/Ergo-dspark` @ `dd6ea892381880c614a3b6167efb37ebd6dc781f` |

The image is built from a vLLM pull request that was not merged when we measured. The patches in this repository attach to that build by module path and replace one file at `/usr/local/lib/python3.14/dist-packages/vllm/models/ergo/model.py`. Check that the original file in your image has MD5 `62515ae3ecc4fef4d0370574699ec47e` before mounting over it.

## 3. Prepare every node

1. Bring up the RoCE fabric with matching MTU on all ports. Find both HCA names (`ibv_devices`), the IPv4 RoCEv2 GID index (`show_gids`) and the fabric netdev.
2. Download both repositories at the pinned revisions and verify every file. Budget about 640 GB per node for weights, plus image and cache space.
3. Pull the pinned image on every node and confirm the image ID is identical.
4. Clone this repository to the same path on every node (the example uses `/opt/dgx8-ergo`).
5. Copy `configs/node.example.json` to `configs/node.local.json` and set `rank` (0–7), `fabric_ip`, `master_ip` (rank 0's fabric address), `roce_hcas`, `roce_gid_index`, `bootstrap_ifname` and the paths. The renderer refuses to run while placeholders remain.
6. Make sure no other GPU workload is running and that the node has well over 112 GiB free. Dropping the page cache before start is what we did (`pre_command` can hold your own command for that).

## 4. Start

On each node:

```bash
python3 scripts/render-command.py configs/node.local.json
```

Run the printed commands on that node. **Order: rank 7 down to rank 0.** The commands:

1. create the cache and live directories and copy `verify_cap_live.json` and the replication tables into the live directory if they are missing;
2. start the memory watchdog for the container;
3. `docker run` the pinned image with the patches mounted.

Readiness: `curl http://127.0.0.1:18051/health` on rank 0 returns 200. This took about 9 minutes for us. The engine timeout is set to 3,600 s. The API binds to loopback only; expose it yourself if you need to.

Send one short request before measuring anything. The first request of each new shape compiles kernels and is slow.

## 5. What each setting does

### `vllm serve` arguments

| Argument | Value | Why |
|---|---|---|
| `--tensor-parallel-size` / `--nnodes` | 8 / 8 | One GPU per node, `--distributed-executor-backend mp` |
| `--enable-expert-parallel`, `--all2all-backend` | on, `allgather_reducescatter` | Each rank owns a slice of the experts |
| `--moe-backend` | `humming` | Grouped expert GEMM with MXFP4 weights; Marlin was 1.3× slower in isolation |
| `--attention-backend` | `FLASHINFER` (target), `FLASH_ATTN` (drafter) | |
| `--max-model-len` | 1,048,576 | |
| `--kv-cache-memory-bytes` | 10,750,000,000 | Gives 1,064,323 KV tokens in BF16 with 12 slots. FP8 KV was not available on this path |
| `--max-num-seqs` | 12 | 8 leaves more memory; 12 is the largest we ran |
| `--gpu-memory-utilization` | 0.85 | 0.92 failed to start: not enough free memory |
| `--max-num-batched-tokens` | 8192 | Prefill chunk |
| `--quantization-config` | see below | Online quantization of linear layers at load |
| `--speculative-config` | DSpark, 5 tokens, `probabilistic` draft sampling, `block` rejection, drafter quantized `fp8_per_channel` | 4 tokens gave higher C8 throughput and lower code speed |
| `--draft-kv-pool` | on | |
| `--tool-call-parser ergo`, `--reasoning-parser ergo` | on | |

Online quantization targets:

| Target | Scheme |
|---|---|
| `*.attention.wqkv`, `*.up`, `*.down` | `fp8_per_channel` |
| `*.attention.wo`, `*.shared_*` | `nvfp4_weight_only` |

Routed expert weights stay in the checkpoint's MXFP4. `mxfp4` for linear layers is not usable on this GPU.

### Humming

| Variable | Value |
|---|---|
| `VLLM_HUMMING_MOE_GEMM_TYPE` | `grouped` |
| `VLLM_HUMMING_INPUT_QUANT_CONFIG` | `{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32}` — activations in MXFP8 |

MXFP4 activations (W4A4) were rejected: relative L2 error 0.119 and no speed gain.

### Model-file patch (`patches/vllm/models/ergo/model.py`)

| Variable | Value | Effect |
|---|---|---|
| `ERGO_MERGE_SHARED_ROUTED_AR` | 1 | One all-reduce for routed + shared expert outputs instead of two (via a pre-allocated contiguous buffer, avoiding per-layer `torch.cat`) |
| `ERGO_PARALLEL_SHARED_STREAM` | 1 | Shared expert (with fused Triton ReLU²) runs on a second CUDA stream while routing kernels run |
| `ERGO_PARALLEL_SHARED_MAX_M` | 128 | Largest batch that uses the overlap |

`ERGO_TP_EXPERTS=1` (TP-sharded experts, no expert parallel) exists in the file and is off. It lowered prefill to about 780 tok/s.

### Import hooks (`patches/ergo_opt/`, loaded through `PYTHONPATH` and `sitecustomize.py`)

| Variable | Value | Effect |
|---|---|---|
| `ERGO_ROCE_AR`, `ERGO_ROCE_AG`, `ERGO_ROCE_MAX_SIZE` | 1, 1, `4MB` | Route TP all-reduce (up to `ERGO_ROCE_MAX_SIZE`) and all-gather (up to `ERGO_ROCE_MAX_GATHER`, default `4MB`) through `b12x.comm.roce`; larger payloads fall back to NCCL |
| `ERGO_FAST_FINALIZE` | 1 | One Triton kernel for per-expert RMSNorm, un-permute and weighted sum |
| `ERGO_STATIC_HOTREP` | path to `expert_hotrep_32_v2.pt` | Replication table loaded at start (section 6) |
| `ERGO_LOGICAL_ROUTER` | 1 | Router keeps 256 logical experts and maps to physical slots afterwards |
| `ERGO_NO_MXFP8_EMUL` | 0 | Only relevant to the Marlin path |
| `ERGO_DSPARK_FAST`, `ERGO_DSPARK_TOPK`, `ERGO_DSPARK_FUSED_TOPK` | 1, 512, 1 | Shards the drafter's `fc` projection across TP8, aligns draft logit cache dtype to BF16, and samples from its top 512 tokens in one fused Triton kernel |
| `ERGO_DRAFT_HEAD_FP8`, `ERGO_TARGET_HEAD_FP8` | 1, 1 | Target and drafter share one FP8 LM head |
| `ERGO_VERIFY_CAP`, `ERGO_VERIFY_CAP_MIN`, `ERGO_VERIFY_ALPHA` | `conf:0.11`, 1, 0.0 | Verification cap (section 7) |
| `ERGO_VERIFY_CAP_FILE`, `ERGO_VERIFY_CAP_STATS` | files in the live directory | Live settings and counters |

Set `ERGO_OPT_ENABLE=0` to disable every hook without removing the mounts.

### NCCL and misc

`NCCL_NET=IB`, both HCAs in `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX` for RoCEv2 IPv4, `NCCL_CROSS_NIC=1`, `NCCL_MAX_NCHANNELS=8`, `NCCL_NVLS_ENABLE=0`, `NCCL_CUMEM_ENABLE=0`. NCCL still carries bootstrap and anything above the RDMA size limit. `VLLM_ALLREDUCE_USE_SYMM_MEM=0`, `TORCH_CUDA_ARCH_LIST=12.1a`, `CUTE_DSL_ARCH=sm_121a`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `VLLM_USE_RUST_FRONTEND=1`.

## 6. Hot-expert replication

Expert parallel puts 32 experts on each rank. Routing is uneven: on our sample the busiest rank carried 1.47× the mean load on average and up to 2.39× in the worst layer, and every all-reduce waits for it.

`configs/hotrep/expert_hotrep_32_v2.pt` is a per-layer placement table built from a routing histogram of 7,441 tokens of our own prompts. In each layer the 4 most-used experts are placed on 3 different ranks and the next 24 on 2 ranks, 288 physical slots in total (36 per rank). At decode time a kernel assigns each selected expert to its least-loaded copy. The copies hold identical weights, so the result does not change; only where the work runs does.

Switching replication on and off in the same running container (`"hotrep": 0/1` in the live file) changed the step time by 7–9 ms.

`expert_hotrep_40_v2.pt` (4 × 3-way + 32 × 2-way, 37 slots per rank) is the table used by the `r16` variant. It needs more memory.

The table reflects our prompt mix. `tools/ergo-r11-precheck_v1.py` and `tools/ergo-build-hotrep40_v1.py` are the scripts that built the two tables from a histogram file; they are included as run and expect our paths.

## 7. Verification cap

Each step verifies up to 5 draft tokens. Every verified token row reads its own set of experts, so verifying rows that will be rejected is expensive. The drafter has a confidence head; with `conf:0.11` the rows after the point where the running product of confidences falls below 0.11 are masked out of the expert computation for that step.

The live file is re-read while serving:

```json
{"name":"r22_init_conf011_k5","spec":"conf:0.11","kmin":1,"kmax":5,"hotrep":1,"alpha":0.0,"nonce":1}
```

Change `spec`, `kmax` or `hotrep`, bump `nonce`, and replace the file atomically (`mv`). We tuned the threshold on English essay prompts. Thresholds between 0.08 and 0.18 were all within about 1 tok/s on those prompts.

## 8. Memory guard

GB10 memory is shared between CPU and GPU. When it runs out the node hangs and has to be power-cycled. Keep both guards:

- Docker `--memory 112g --memory-swap 118g`.
- `scripts/memwatch-selfkill.sh` on every node: kills the container after two consecutive readings of `MemAvailable` below 4,096 MB (2 s apart).

Observed `MemAvailable`: 8–9 GB after start, 6 GB right after a 1,004K-token request. Several long-context requests in parallel across 12 slots were not tested.

## 9. Variants we measured

| Config | Difference from `r22` | Prose C1 | Code C1 | Prose C8 |
|---|---|---:|---:|---:|
| `r22` | — | 35.07 | 59.50 | 90.16 |
| `r18` | 8 slots, smaller KV pool (1,050,101 tokens) | 34.71 | 59.73 | 92.08 |
| `r16` | 8 slots, 4 draft tokens, `HotRep-40-v2` | 35.65 | 56.43 | 98.32 |

## 10. Stop

`docker stop -t 25 <container>` on every node. The watchdog exits by itself once the container is gone.
