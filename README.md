# Amazon Ergo on 8 × DGX Spark

Our serving recipe for the **official Amazon Ergo MXFP4 checkpoint** (1.1T parameters, 256 experts, top-8) running across eight GB10 nodes with **vLLM, TP8 + expert parallel, Humming MXFP4×MXFP8 expert kernels, RDMA all-reduce, static hot-expert replication and the DSpark drafter**.

This is the configuration (`r22`) behind our December 3, 2026 measurements:

| Workload | Measured result |
|---|---:|
| English prose decode, single stream | **35.1 tok/s** |
| Code decode, single stream (4,096 tokens) | **59.5 tok/s** |
| Prose aggregate, 8 concurrent streams | **90.2 tok/s** |
| Prose aggregate, 12 concurrent streams | **103.5 tok/s** |
| ~171K prefill, single cold request | **1,559 input tok/s** · 109.7 s TTFT |
| ~518K prefill, single cold request | **1,265 input tok/s** · 409.7 s TTFT |
| ~1,004K prefill, single cold request | **1,013 input tok/s** · 991.1 s TTFT |
| Configured context / KV pool | **1,048,576 tokens** / 1,064,323 tokens (BF16) |

All decode figures are streaming, temperature 0, thinking off, and exclude TTFT. Prose and code use different prompts and are not interchangeable. The 518K and 1,004K prefill requests each ended with a needle question that was answered correctly. See [method and limits](docs/validation.md).

**Read these before quoting the numbers:**

- **Korean prose is about 25 tok/s**, not 35. The drafter accepts 1.65 tokens per step in Korean against about 2.5 in English (measured on the sibling `r18` configuration).
- **End-to-end output quality against the stock MXFP4 path has not been measured.** This stack quantizes expert activations to MXFP8, attention and dense layers to FP8, the attention output projection and the shared expert to NVFP4, and the LM head to FP8. Evidence so far is per-layer similarity, a four-item correctness probe and needle recall. No full-model top-1 agreement or KL figure exists yet.
- **Memory headroom is thin.** Nodes had 8–9 GB available after start and 6 GB right after the 1M-token request, against a 4 GB watchdog kill threshold.

**Status:** reference package. The numbers come from the deployed stack. This extracted package has **not** been rebuilt or revalidated end-to-end on eight GPUs. What has been checked: patch files match the deployed ones except for comment lines (hashes of the published files in `versions.lock.json`), and `scripts/render-command.py` reproduces the deployed container's environment variables, Docker flags and `vllm serve` arguments token for token. No prebuilt image and no weights are provided.

## Where the speed came from

The stock path in the vLLM Ergo image (Marlin experts, NCCL) decoded prose at 13 tok/s without the drafter and 23 tok/s with it. One decode step took 114 ms: 39 ms in all-reduce (about 15 ms of wire time, the rest waiting for the rank where hot experts pile up), 37 ms in expert kernels, 14 ms in attention and dense GEMMs, 17 ms between steps in the LM head and drafter.

| Change | What it does |
|---|---|
| Humming grouped experts, MXFP4 weights × MXFP8 activations | Replaces Marlin. Reads expert weights at 261–267 GB/s on GB10 |
| RDMA all-reduce / all-gather (`b12x.comm.roce`, already in the image) | Replaces NCCL for the 128 all-reduces per step |
| Static hot-expert replication (`HotRep-32-v2`) | The 4 hottest experts per layer are loaded on 3 ranks and the next 24 on 2 ranks; a router picks the least-loaded copy. About −8 ms/step |
| Shared-expert overlap on a second CUDA stream | Runs the shared expert (with fused Triton ReLU²) while the router kernels run, writing into a pre-allocated buffer (no per-layer `torch.cat`). About −1.5 ms/step |
| Shared FP8 LM head, TP8 drafter `fc`, fused top-512 sampler | Cuts the between-step cost |
| Confidence cap on verification (`conf:0.11`) | Stops verifying draft tokens the drafter itself is unsure about |
| Per-target online quantization | FP8 for `wqkv` and dense layers, NVFP4 for `wo` and the shared expert |

Result: 114 ms → about 71 ms per step. Things that did **not** help here: vLLM's runtime EPLB (background rebalancing fought the RDMA path, +9.7 ms/step), other 4-bit weight formats (slower than MXFP4 on this hardware), TP-sharded experts, `NCCL_ALGO` changes.

SGLang's Ergo image refuses MXFP4 on non-SM100 GPUs, so vLLM was the only engine that ran this checkpoint on GB10 at the time.

## Start here

- [Detailed serving recipe](docs/serving-recipe.md): topology, version pins, every flag and environment variable, memory guard, warmup.
- [Validation scope and measurement method](docs/validation.md).
- [Pinned provenance](versions.lock.json), [configuration](configs/r22.json), [measured results](benchmarks/summary.csv) with [raw outputs](benchmarks/raw/).

## Configuration

| Setting | Value |
|---|---|
| Model | `Amazon-FMR/Ergo` · revision `5700ec7df58ec686f71aff5705e640c03aa530f9` (MXFP4, 626.1 GB) |
| Drafter | `Amazon-FMR/Ergo-dspark` · revision `dd6ea892381880c614a3b6167efb37ebd6dc781f` (6.5 GB) |
| Image | `vllm/vllm-openai:amazon-fmr-ergo` pinned by digest in `versions.lock.json` |
| Distributed layout | 8 nodes · TP8 · expert parallel · `allgather_reducescatter` |
| Expert backend | Humming grouped GEMM, MXFP4 weights × MXFP8 activations |
| Speculation | DSpark, 5 draft tokens, block rejection sampling, verification cap `conf:0.11` |
| Context / KV | 1,048,576 / 10.75 GB BF16 per node |
| Maximum active requests | 12 |
| Memory | GPU utilization 0.85 · Docker 112 GiB · 4 GiB OS-available watchdog |
| API | OpenAI-compatible, loopback bind · tool calls and reasoning parser enabled |

## Use

```bash
git clone https://github.com/Lightfoundry/dgx8-ergo.git /opt/dgx8-ergo
cd /opt/dgx8-ergo
cp configs/node.example.json configs/node.local.json   # edit: rank, fabric address, HCAs, paths
python3 scripts/render-command.py configs/node.local.json
```

The renderer only prints commands. Review them, then run them on that node. Do this on all eight nodes, **rank 7 first and rank 0 last**. Rank 0 serves the API; the others run `--headless`. Startup took about 9 minutes on our cluster. Full steps are in the [recipe](docs/serving-recipe.md).

The patches match one image digest. They hook vLLM internals by module path and replace one model file, so a different image build will most likely break them.

## Layout

| Path | Content |
|---|---|
| `patches/vllm/models/ergo/model.py` | Patched vLLM Ergo model file (mounted over the image's copy), plus a diff against the original |
| `patches/ergo_opt/` | Import-time hooks: RDMA communicator, expert kernels and replication router, drafter, verification cap |
| `configs/` | `r22` settings, node template, live verification-cap file, replication tables |
| `scripts/` | Command renderer, memory watchdog |
| `bench/` | The benchmark scripts that produced the numbers |
| `tools/` | Micro-benchmarks and the replication-table builders, as run |
| `benchmarks/` | Summary CSV and raw JSON outputs |

## License

Our code is AGPL-3.0 (`LICENSE`). `patches/vllm/models/ergo/model.py` is a modified vLLM file and stays under Apache-2.0 (`licenses/LICENSE.vllm-Apache-2.0`). See `NOTICE`. Model weights are not included; the Ergo weights are under Amazon's Ergo open-weights license and must be downloaded from the publisher.
