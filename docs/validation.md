# Validation scope and measurement method

## What was measured, and on what

All numbers were taken on December 3, 2026 on the deployed stack: eight DGX Spark nodes, the pinned image, the patch files whose hashes are in `versions.lock.json`. Requests went to rank 0's loopback API. No other workload ran on the nodes.

| Benchmark | Script | Method |
|---|---|---|
| Prose C1, code C1, prose C8, 171K prefill | `bench/gr8-ds41-bench_v1.py --long` | One discarded warm request. Prose: 512 tokens × 3, median. Code: 4,096 tokens × 3, median. C8: 8 streams × 256 tokens, 2 batches, aggregate over wall time. Streaming, temperature 0, thinking off. Decode rate excludes TTFT |
| 8-essay prose | `bench/ergo-prose8-bench_v1.py` | Eight different essay prompts, one stream. Run twice on `r22`: medians 32.87 and 33.91 tok/s |
| Concurrency curve | `bench/ergo-concurrency-curve_v1.py` | 1/2/4/8/12 streams, then one stream again |
| Long-context prefill | `bench/ergo-prefill-ctx_v1.py` | Synthetic document with one needle line, question at the end. Rate = prompt tokens ÷ TTFT, cold (no prefix-cache hit) |
| Correctness probe | `bench/ergo-correctness_v1.py` | Korean answer, tool call, thinking off, 105K-token needle. 4 of 4 passed |
| Speculation probe | `bench/ergo-spec-probe_v1.py` | Per-position DSpark acceptance, total tokens/step, and step latency via `/metrics` counter deltas (`spec-probe-c8.jsonl`, `spec-probe-p1.jsonl`, `spec-probe-r22.jsonl`) |
| Korean, temperature > 0 | `bench/ergo-extended-eval_v1.py` | Run on `r18` (same stack, 8 slots), not on `r22` |

Raw outputs are in `benchmarks/raw/`.

## What was not measured

- **Output quality against the unmodified path.** No full-model top-1 agreement, KL or task benchmark compares this stack with the stock Marlin/BF16-activation path. The lossy pieces are: MXFP8 expert activations (relative L2 0.013 on one layer's real weights), FP8 `wqkv` and dense layers, NVFP4 `wo` (cosine 0.9954) and shared expert (cosine 0.9955), FP8 LM head (top-1 match 1.0 on the check sample). Per-layer figures do not bound the end-to-end effect.
- **Korean on `r22` itself.** The 24.6 tok/s median is from `r18`.
- **Mixed load.** No test with several long-context requests at once, or long runs over many hours.
- **Other workloads.** The verification-cap threshold was tuned on English essays. Tool-heavy or long-thinking workloads were not swept.
- **This package end to end.** The files were extracted from the working tree after the measurements. They have not been used to start the cluster from a clean clone.

## What was checked on the package

- Patch files and replication tables were compared by SHA-256 with the files on rank 0 of the running `r22` deployment on December 3. The replication tables are byte-identical. The patch files differ from the deployed ones only in comment lines (seven lines across six files); `versions.lock.json` holds the hashes of the files as published here.
- `scripts/render-command.py`, given our site values, produces the same environment variables, the same Docker flags and the same `vllm serve` argument list as the command that started `r22`. Mount sources differ by design (they point into this repository); in-container paths are the same. The package also adds two copy lines for the live directory and uses the image digest instead of the tag.
- `scripts/memwatch-selfkill.sh` is our watchdog with comments translated and one site-specific cache-drop line removed; it passed `bash -n` only.

## Variance

Single-stream prose on `r22`: 35.36 / 35.07 / 35.02 on the fixed prompt; 30.4–35.1 across eight different essays. Treat differences of about 1 tok/s between configurations as noise unless they come from an in-place A/B.
