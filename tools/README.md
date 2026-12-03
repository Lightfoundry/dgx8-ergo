# tools

Micro-benchmarks and table builders, included **as run** on our cluster. They expect our paths (`/var/tmp/models/Ergo`, `/var/tmp/ergo-patches/live/...`) and must run inside the pinned image on a GB10 node with the serving container stopped. They are reference material, not supported tooling.

| File | Purpose |
|---|---|
| `ergo-moe-kernel-bench_v2.py` | Marlin vs Humming expert kernels on real layer-1 weights |
| `roce-allreduce-bench-ergo_v1.py` | 8-node RDMA all-reduce / all-gather latency |
| `ergo-r11-precheck_v1.py` | Builds `expert_hotrep_32_v2.pt` from a routing histogram; LM-head quantization check |
| `ergo-build-hotrep40_v1.py` | Builds `expert_hotrep_40_v2.pt` |
| `ergo-r15-stream-overlap-bench_v1.py` | Second-stream shared-expert overlap |
