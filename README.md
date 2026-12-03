# Amazon Ergo on 8 × DGX Spark

Serving recipe and custom vLLM runtime patches for the **official Amazon Ergo MXFP4 checkpoint** (`1.1T` total / `~53B` active parameters, 64 layers, 256 routed experts top-8 + shared expert) across eight DGX Spark (`GB10`, 128 GB unified LPDDR5x, `273 GB/s` per node) nodes over dual-port 200G RoCEv2.

Headline measurements on our standing **`r22`** configuration (`MNS=12`, 5-token `Ergo-dspark`):

| Workload | Measured result |
|---|---:|
| English prose decode, single stream | **35.1 tok/s** (`35.7` on `r16`) |
| Code decode, single stream (4,096 tokens) | **59.5 tok/s** (`59.7` on `r18` · `60.0` on `r21`) |
| Prose aggregate, 8 concurrent streams | **90.2 tok/s** (`98.3` on `r16`) |
| Prose aggregate, 12 concurrent streams | **103.5 tok/s** (`TTFT <= 0.79 s`, zero queueing) |
| ~171K prefill, single cold request | **1,559 input tok/s** · 109.7 s TTFT |
| ~518K prefill, single cold request | **1,265 input tok/s** · 409.7 s TTFT |
| ~1,004K prefill, single cold request | **1,013 input tok/s** · 991.1 s TTFT |
| Configured context / lossless KV pool | **1,048,576 tokens** / 1,064,323 tokens (BF16) |

All decode figures are streaming, `temperature=0`, thinking off, and exclude TTFT. The 518K and 1,004K prefill runs each end with a random midpoint needle query answered accurately (`PLUM-*`). Full methodology is in [docs/validation.md](docs/validation.md); raw outputs are in [benchmarks/raw/](benchmarks/raw/).

## Drafter vs. kernel/RDMA contribution

At `~53B` active parameters (`4.25 bpw`), unspeculated 1-token decode is bound by per-node memory bandwidth, EP8 expert load imbalance, and 128 RoCE collectives per token (`13.1 tok/s` on stock vLLM). Speculative decoding with the 5-token `Ergo-dspark` drafter supplies the token-per-step multiplier, while our kernel, quantization, RDMA, and expert-placement patches cut per-step DSpark latency by **35–44%**:

| Stage | Prose C1 | Code C1 | Step latency (prose / code) | Total tok/step (prose / code) |
|---|---:|---:|---:|---:|
| `b1` — Stock vLLM (Marlin + NCCL, no drafter) | 13.1 tok/s | 13.1 tok/s | ~76 ms / ~76 ms | 1.00 / 1.00 |
| `c8` — Stock vLLM + 5-token DSpark (no patches) | 19.2 tok/s | 37.4 tok/s | 127.8 ms / 131.8 ms | 2.57 / 4.92 |
| `p1` — + Merged all-reduce + FP8 linear | 23.0 tok/s | 45.3 tok/s | 114.1 ms / 118.7 ms | 2.60 / 4.92 |
| `r22` — Full patched stack + 5-token DSpark (`MNS=12`) | **35.1 tok/s** | **59.5 tok/s** | **71.3 ms / 86.3 ms** | **2.44 / 4.90** |
| `r16` / `r21` — Variant peaks (`SPECN=4` / NVFP4 drafter) | **35.7 tok/s** (`r16`) | **60.0 tok/s** (`r21`) | **69.2 ms** (`r16`) / **85 ms** | 2.44 / 4.85 |

Per-position DSpark acceptance rates on `r22` ([spec-probe-r22.jsonl](benchmarks/raw/spec-probe-r22.jsonl)):
- **Code (1,024 tokens):** `[94%, 87%, 77%, 71%, 62%]` → **4.90 tok/step** (1 target + 3.90 accepted draft tokens).
- **English prose:** `[71%, 43%, 21%, 10%, 4%]` → **2.44 tok/step** (confidence cap `conf:0.11` masks low-confidence tail draft tokens out of MoE dispatch so rejected tail rows do not waste expert weight reads).

## Where the step-time reduction came from

On the stock DSpark path (`p1`, `114.1 ms/step`), CUPTI profiling showed `39 ms` in NCCL all-reduce (`~15 ms` wire time + `~24 ms` stall waiting on the hottest EP8 rank), `37 ms` in Marlin expert GEMMs, `14 ms` in attention/dense GEMMs, and `17 ms` between steps in `lm_head` and the drafter.

| Component | What it changes |
|---|---|
| Humming grouped experts (`MXFP4 × MXFP8`) + Triton finalize | Replaces Marlin + 10 post-GEMM2 ATen ops. Sustains `261–267 GB/s` (`97.7%` of GB10 peak) on expert weight reads |
| Dual-rail RDMA collectives (`b12x.comm.roce`) | Replaces NCCL RING for the 128 TP all-reduces/step (`98 KB` in `59 us`) and BF16 logit all-gathers up to `4 MB` |
| Load-time static hot-expert replication (`HotRep-32-v2`) | Places the 4 hottest experts/layer on 3 ranks and the next 24 on 2 ranks (36 physical slots/rank) while keeping the power-of-two `E=256` router. Saves `7.6–8.6 ms/step` in live in-container A/B |
| 2-stream CUDA Graph shared-expert overlap | Runs the shared expert (with fused Triton `ReLU²`) on a side stream beneath router/dispatch latency and writes into a pre-allocated contiguous buffer (eliminating 63 `torch.cat` ops/step). Saves `~1.5 ms/step` |
| Shared FP8 `lm_head` + TP8 drafter `fc` + fused top-512 sampler | Shares one `Fp8Ptpc` `lm_head` across target and drafter (`+537 MB/node`), shards DSpark `fc` across TP8 (`3.14 → 0.25 ms`), and fuses Markov + Gumbel top-512 sampling into one Triton kernel |
| Dynamic verification cap (`conf:0.11`) | Prunes low-confidence tail draft tokens from MoE `topk_ids` in two single-warp Triton kernels |
| Per-target online quantization | `fp8_per_channel` on `wqkv`/`up`/`down`; `nvfp4_weight_only` on `attention.wo` and `shared_*` |

Approaches tested and rejected: vLLM's runtime EPLB (`NixlEplbCommunicator` background transfers contended with decode RDMA for `+9.7 ms/step`), W4A4 MXFP4 activations (`rel_l2 = 0.119` with no decode gain), other 4-bit weight formats (`INT4-g128` measured `10–35%` slower than `Humming MXFP4` on SM121a), and TP-sharded routed experts (`prefill` dropped to `~780 tok/s`). SGLang's Ergo build rejects MXFP4 on non-SM100 GPUs.

## Quick start

```bash
git clone https://github.com/Lightfoundry/dgx8-ergo.git /opt/dgx8-ergo
cd /opt/dgx8-ergo
cp configs/node.example.json configs/node.local.json   # edit rank, fabric IP, HCAs, paths
python3 scripts/render-command.py configs/node.local.json
```

`render-command.py` only prints the per-node startup commands so you can inspect them before running. Launch **rank 7 down to rank 0**; rank 0 serves the OpenAI-compatible API on `127.0.0.1:18051` and ranks 1–7 run `--headless`. Cold startup + CUDA Graph capture takes ~9 minutes.

Full setup details:
- [Detailed serving recipe](docs/serving-recipe.md): topology, version pins, every flag and environment variable, memory guard, and live `VerifyCap` tuning.
- [Validation scope and measurement method](docs/validation.md).
- [Pinned provenance](versions.lock.json), [r22 config](configs/r22.json), [summary CSV](benchmarks/summary.csv), and [raw JSON/JSONL logs](benchmarks/raw/).

## Configuration (`r22`)

| Setting | Value |
|---|---|
| Model | `Amazon-FMR/Ergo` · `5700ec7df58ec686f71aff5705e640c03aa530f9` (MXFP4, 626.1 GB) |
| Drafter | `Amazon-FMR/Ergo-dspark` · `dd6ea892381880c614a3b6167efb37ebd6dc781f` (6.5 GB) |
| Container image | `vllm/vllm-openai:amazon-fmr-ergo` pinned by digest in `versions.lock.json` |
| Parallelism | 8 nodes · TP8 (attention/dense/shared) + EP8 (256 routed experts, `allgather_reducescatter`) |
| Expert kernel | Humming grouped GEMM (`MXFP4` weights × `MXFP8` activations) + static `HotRep-32-v2` |
| Speculation | DSpark, 5 draft tokens, `probabilistic` draft / `block` rejection, `conf:0.11` cap |
| Context / KV | `1,048,576` max len / `10.75 GB` BF16 KV per node (`1,064,323` tokens) · `max_num_seqs = 12` |
| Memory guards | `--gpu-memory-utilization 0.85` · Docker `112 GiB` limit · host `4 GiB` `MemAvailable` watchdog |

## Layout

| Path | Content |
|---|---|
| `patches/vllm/models/ergo/model.py` | Patched Ergo model file (mounted over the container copy) + `.diff` against stock |
| `patches/ergo_opt/` | Import-time hooks (`sitecustomize.py`): RDMA collectives, Humming finalize + HotRep, DSpark fast path, `VerifyCap` |
| `configs/` | `r22.json`, `node.example.json`, `verify_cap_live.json`, `hotrep/*.pt` placement tables |
| `scripts/` | `render-command.py` command generator and `memwatch-selfkill.sh` UMA watchdog |
| `bench/` | HTTP benchmark scripts used for decode, concurrency, correctness, and 1M needle recall |
| `tools/` | Standalone SM121a kernel/RDMA microbenchmarks and hot-expert table builders |
| `benchmarks/` | `summary.csv` and raw benchmark outputs |

## Notes and limits

- **Language-dependent draft acceptance:** Korean prose averages `~24.9 tok/s` (`24.6` median across 4 essays on sibling `r18`, `1.65 tok/step` at `66.4 ms/step`) because DSpark accepts fewer Korean tokens per step than English (`~2.45 tok/step`).
- **Quantization quality scope:** Layer-level checks were verified on real Ergo weights (`MXFP8` expert activations `cos = 0.99992`, `NVFP4` `wo` `cos = 0.9954`, `NVFP4` shared expert `cos = 0.9955`, shared `FP8` `lm_head` `cos = 0.99928` / `top1_match = 1.0`), alongside 4/4 correctness probes and 105K–1,004K needle recall. A full-corpus KL / benchmark suite against unmodified BF16-activation Marlin has not been run yet.
- **UMA memory margin:** Nodes settle at `8–9 GB` `MemAvailable` after boot and `6 GB` immediately after a 1,004K-token request (above the `4 GB` watchdog threshold). Keep both the Docker cgroup limit and host `memwatch-selfkill.sh` enabled.
- **Image coupling:** The hooks attach to internal vLLM symbols in the pinned `amazon-fmr-ergo` image digest (`versions.lock.json`) and will need adjustment when upstream Ergo PRs land on `main`. This extracted repo was verified by SHA-256 and token-for-token command diff against our live `r22` cluster, not re-bootstrapped from a fresh clone.

## License

Original code in this repository is licensed under AGPL-3.0 (`LICENSE`). `patches/vllm/models/ergo/model.py` is derived from vLLM and remains under Apache-2.0 (`licenses/LICENSE.vllm-Apache-2.0`; see `NOTICE`). No model weights are distributed here.
