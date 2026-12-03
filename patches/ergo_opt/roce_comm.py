"""roce_comm.py — Hook b12x.comm.roce (RoCEnante 1-shot RDMA AllReduce/AllGather) into vLLM CudaCommunicator.

Enabled when ERGO_ROCE_AR=1 on multi-node TP groups (unique_name startswith 'tp').
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import os
import torch
import torch.distributed as dist


def _parse_bytes(val: str, default: int) -> int:
    raw = (val or "").strip().upper()
    if not raw:
        return default
    mult = 1
    for suf, m in (("GB", 1 << 30), ("G", 1 << 30), ("MB", 1 << 20), ("M", 1 << 20), ("KB", 1 << 10), ("K", 1 << 10), ("B", 1)):
        if raw.endswith(suf):
            raw = raw[: -len(suf)].strip()
            mult = m
            break
    return int(float(raw) * mult)


class ErgoRoceAllReduceAdapter:
    """Adapter matching vLLM CudaCommunicator.ca_comm + TP AllGather interface."""

    registers_graph_buffers: bool = False

    def __init__(self, cpu_group, device: torch.device) -> None:
        self.disabled = True
        self.registers_graph_buffers = False
        self._runtime = None
        self._prepared = None
        self._rank = dist.get_rank(group=cpu_group)
        self._world_size = dist.get_world_size(group=cpu_group)
        self._announced_ar = False
        self._announced_ag = False

        max_size = _parse_bytes(os.environ.get("ERGO_ROCE_MAX_SIZE", "2MB"), 2 * 1024 * 1024)
        max_gather = _parse_bytes(os.environ.get("ERGO_ROCE_MAX_GATHER", "4MB"), 4 * 1024 * 1024)
        enable_ag = os.environ.get("ERGO_ROCE_AG", "1").strip() not in ("0", "false", "off")
        self._enable_ag = enable_ag

        try:
            from b12x.comm import roce
            from b12x.comm.roce import _allgather_cute
            from b12x.comm.roce._oneshot_cute import get_launcher
            from b12x.comm.roce._preparation import _PreparedRoce
            from b12x.comm.roce.roce_oneshot import _DTYPE_NAMES

            if getattr(roce, "API_VERSION", None) != 1 or not roce.is_supported(device):
                reason = "unsupported device or API_VERSION != 1"
            else:
                reason = None
        except Exception as exc:
            reason = f"import error: {exc}"

        votes = [None] * self._world_size
        dist.all_gather_object(votes, (reason, max_size, max_gather), group=cpu_group)
        bad = [f"r{i}:{v[0]}" for i, v in enumerate(votes) if v[0] is not None]
        if bad or len({(v[1], v[2]) for v in votes}) != 1:
            if self._rank == 0:
                print(f"[ergo_opt.roce] disabled across ranks: {bad}", flush=True)
            return

        try:
            runtime = roce.AllReduce.from_exchange_group(
                exchange_group=cpu_group,
                device=device,
                max_size=max_size,
                max_gather_bytes=max_gather,
            )
            ordinal = runtime.device.index or 0
            common = (
                runtime.world_size,
                runtime.rank,
                int(runtime._threads),
                int(runtime._layout.slots),
                int(runtime._layout.flag_stride),
                int(runtime.rail_count),
                ordinal,
            )
            dtypes = (torch.bfloat16, torch.float16, torch.float32)
            with torch.cuda.device(ordinal):
                reduce_launchers = {dt: get_launcher(_DTYPE_NAMES[dt], *common) for dt in dtypes}
                gather_launcher = _allgather_cute.get_launcher(*common)
                runtime._prepare_resources(dtypes, padded_gather=True)
            self._runtime = runtime
            self._prepared = _PreparedRoce(runtime, reduce_launchers, gather_launcher)
            self.disabled = False
            atexit.register(self.close)
            if self._rank == 0:
                print(
                    f"[ergo_opt.roce] ARMED RoCEnante: world={self._world_size} "
                    f"hcas={runtime.hca_names} rails={runtime.rail_count} "
                    f"max_ar={max_size}B max_ag={max_gather}B ag={enable_ag}",
                    flush=True,
                )
        except Exception as exc:
            if self._rank == 0:
                print(f"[ergo_opt.roce] init failed: {exc!r}", flush=True)
            self.close()

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        return not self.disabled and self._runtime is not None and self._runtime.should_allreduce(inp)

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        if not self.should_custom_ar(inp):
            return None
        if not self._announced_ar and self._rank == 0:
            self._announced_ar = True
            print(
                f"[ergo_opt.roce] first all_reduce shape={tuple(inp.shape)} dtype={inp.dtype} "
                f"bytes={inp.numel() * inp.element_size()}",
                flush=True,
            )
        return self._runtime._run_prepared_all_reduce(inp, prepared=self._prepared)

    def custom_all_gather(self, inp: torch.Tensor) -> torch.Tensor | None:
        return None

    def custom_reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor | None:
        return None

    def maybe_all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor | None:
        if self.disabled or not self._enable_ag or self._runtime is None:
            return None
        if dim < 0:
            dim += inp.dim()
        if not self._runtime.should_all_gather(inp, dim):
            return None
        if not self._announced_ag and self._rank == 0:
            self._announced_ag = True
            print(
                f"[ergo_opt.roce] first all_gather shape={tuple(inp.shape)} dtype={inp.dtype} dim={dim}",
                flush=True,
            )
        return self._runtime._run_prepared_all_gather(inp, prepared=self._prepared, dim=dim)

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        if self.disabled or self._runtime is None:
            yield
            return
        with self._runtime.capture(stream=stream):
            yield

    def close(self) -> None:
        rt = self._runtime
        self._runtime = None
        self._prepared = None
        self.disabled = True
        if rt is not None:
            try:
                rt.close()
            except Exception:
                pass


def install(cc_module) -> None:
    if os.environ.get("ERGO_ROCE_AR", "0").strip() in ("0", "", "false", "off"):
        return
    cls = cc_module.CudaCommunicator
    if getattr(cls, "_ergo_roce_patched", False):
        return
    cls._ergo_roce_patched = True

    orig_init = cls.__init__
    orig_all_gather = cls.all_gather
    orig_destroy = getattr(cls, "destroy", None)

    def __init__(self, cpu_group, device=None, device_group=None, unique_name="", *args, **kwargs):
        orig_init(self, cpu_group, device=device, device_group=device_group, unique_name=unique_name, *args, **kwargs)
        self._ergo_roce_comm = None
        prefix = (unique_name or "").split(":")[0]
        if prefix == "tp" and self.world_size > 1 and (self.ca_comm is None or self.ca_comm.disabled):
            from vllm.distributed.parallel_state import in_the_same_node_as

            if not all(in_the_same_node_as(cpu_group, source_rank=0)):
                roce_comm = ErgoRoceAllReduceAdapter(cpu_group, self.device)
                if not roce_comm.disabled:
                    self.ca_comm = roce_comm
                    self._ergo_roce_comm = roce_comm

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        roce_comm = getattr(self, "_ergo_roce_comm", None)
        if roce_comm is not None and not roce_comm.disabled:
            out = roce_comm.maybe_all_gather(input_, dim)
            if out is not None:
                return out
        return orig_all_gather(self, input_, dim=dim)

    cls.__init__ = __init__
    cls.all_gather = all_gather

    if orig_destroy is not None:

        def destroy(self):
            roce_comm = getattr(self, "_ergo_roce_comm", None)
            if roce_comm is not None:
                roce_comm.close()
            return orig_destroy(self)

        cls.destroy = destroy
