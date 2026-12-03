"""sitecustomize.py — Import-time module hook installer for Ergo vLLM optimizations on 8× GB10."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys

_TARGETS: dict[str, list[tuple[str, str]]] = {
    "vllm.distributed.device_communicators.cuda_communicator": [("roce_comm", "install")],
    "vllm.model_executor.layers.fused_moe.experts.marlin_moe": [
        ("fast_moe", "install_marlin"),
        ("verify_cap", "install_marlin_verify_cap"),
    ],
    "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe": [
        ("fast_moe", "install_humming"),
        ("verify_cap", "install_humming_verify_cap"),
    ],
    "vllm.models.ergo.model": [("fast_moe", "install_ergo_model")],
    "vllm.v1.worker.gpu.spec_decode.dspark.utils": [("dspark_fast", "install_dspark_utils")],
    "vllm.model_executor.models.qwen3_dflash": [("dspark_fast", "install_qwen3_dflash")],
    "vllm.model_executor.models.qwen3_dspark": [
        ("dspark_fast", "install_qwen3_dspark"),
        ("verify_cap", "install_markov_prob"),
    ],
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator": [
        ("dspark_fast", "install_dspark_speculator_fast"),
        ("verify_cap", "install_dspark_speculator"),
    ],
    "vllm.v1.worker.gpu.model_runner": [("verify_cap", "install_model_runner")],
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler": [("verify_cap", "install_rejection_sampler")],
}


class _ErgoOptLoader(importlib.abc.Loader):
    def __init__(self, original, hooks: list[tuple[str, str]]) -> None:
        self._original = original
        self._hooks = hooks

    def create_module(self, spec):
        if hasattr(self._original, "create_module"):
            return self._original.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        self._original.exec_module(module)
        for hook_mod, hook_fn in self._hooks:
            mod = __import__(hook_mod)
            getattr(mod, hook_fn)(module)


class _ErgoOptFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._active: set[str] = set()

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in _TARGETS or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self._active.discard(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _ErgoOptLoader(spec.loader, _TARGETS[fullname])
        return spec


if os.environ.get("ERGO_OPT_ENABLE", "1").strip() not in ("0", "false", "off"):
    sys.meta_path.insert(0, _ErgoOptFinder())
