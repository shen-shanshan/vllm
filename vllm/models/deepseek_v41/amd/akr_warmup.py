# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill-size JIT warm-up for DeepSeek-V4.1 with amd_kernels routes on.

FlyDSL 0.5 traces a kernel variant before it looks up the on-disk artifact, so
the first launch of every variant in a process costs 0.3-7 s even with a warm
cache. Startup only runs the captured decode sizes and one profile step, so the
variants only prefill-sized steps select (AITER's MXFP8 GEMMs per tuned M bucket,
batched GEMMs, MegaMoE stages, top-k) were traced while serving: one rank stalls
for seconds and, the DP ranks being in lockstep, all of them wait. On a fresh
DEP8 server that was 289 rank-seconds of tracing in the first five minutes.

`prefill_warmup` runs from `kernel_warmup`, after the KV cache exists and before
graph capture:
1. each distinct linear layer (target and draft) runs its `quant_method.apply` at
   one token count per AITER tuned-GEMM bucket above the captured sizes, and so
   does the grouped wo_a; no collectives, so each rank runs it on its own;
2. whole-model dummy steps at a few prefill sizes, the same on every rank.

`reserve_serving_transient` (same call site) floors the torch growth the
extensible KV cache keeps free at `amd_kernels.serving_transient_gib`. Its
sizing steps measured 10.65 GiB of growth with the routes on (stock 14.55),
which left 17.5 GiB after sizing; a DEP8 step with a 32k-token prefill chunk
beside 96 decodes reached 16.7 GiB (8 GiB of it reserved but unallocated) and
failed to allocate wq_b's 2 GiB output.
"""

import os
import threading
import time
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.model_executor.warmup.kernel_warmup import _aiter_gemm_m_buckets
from vllm.models.deepseek_v41.amd import akr_hooks

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

MODEL_STEP_SIZES = (1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)



# --- DEBUG (OOM investigation): per-phase memory and a min-free sampler. ---
_DBG_GIB = float(1 << 30)


class _FreeSampler:
    """Samples hipMemGetInfo every 20 ms; tracks the lowest free memory."""

    def __init__(self, device) -> None:
        self.device = device
        self.min_free = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        torch.cuda.set_device(self.device)
        while not self.stop.is_set():
            free, _ = torch.cuda.mem_get_info()
            if self.min_free is None or free < self.min_free:
                self.min_free = free
            time.sleep(0.02)

    def take(self) -> float:
        """Lowest free GiB since the last take."""
        v, self.min_free = self.min_free, None
        return float("nan") if v is None else v / _DBG_GIB


def _dbg_mem(tag: str, rank: int, sampler: "_FreeSampler | None", t0: float) -> None:
    free, total = torch.cuda.mem_get_info()
    alloc = torch.cuda.memory_allocated()
    res = torch.cuda.memory_reserved()
    peak_a = torch.cuda.max_memory_allocated()
    peak_r = torch.cuda.max_memory_reserved()
    logger.info(
        "AKRMEM dp%d %-28s t=%6.1f free=%.2f used=%.2f alloc=%.2f reserved=%.2f "
        "nontorch=%.2f peak_alloc=%.2f peak_reserved=%.2f min_free=%.2f",
        rank, tag, time.perf_counter() - t0, free / _DBG_GIB, (total - free) / _DBG_GIB,
        alloc / _DBG_GIB, res / _DBG_GIB, (total - free - res) / _DBG_GIB,
        peak_a / _DBG_GIB, peak_r / _DBG_GIB,
        sampler.take() if sampler is not None else float("nan"),
    )
    torch.cuda.reset_peak_memory_stats()


def gemm_sizes(max_m: int, floor: int) -> list[int]:
    """One token count per AITER tuned-GEMM bucket in (floor, max_m]."""
    return [m for m in _aiter_gemm_m_buckets(max_m) if m > floor]


def model_sizes(max_m: int, floor: int) -> list[int]:
    sizes = {m for m in MODEL_STEP_SIZES if floor < m <= max_m}
    if max_m > floor:
        sizes.add(max_m)
    return sorted(sizes)


def _linear_groups(models: list[torch.nn.Module]) -> list[torch.nn.Module]:
    """One linear layer per distinct quant method and weight geometry."""
    from vllm.model_executor.layers.linear import LinearBase

    seen: dict[tuple, torch.nn.Module] = {}
    for model in models:
        for mod in model.modules():
            w = getattr(mod, "weight", None)
            if (
                not isinstance(mod, LinearBase)
                or getattr(mod, "quant_method", None) is None
                or not isinstance(w, torch.Tensor)
            ):
                continue
            s = getattr(mod, "weight_scale", None)
            key = (
                type(mod.quant_method).__name__,
                int(getattr(mod, "input_size_per_partition", mod.input_size)),
                tuple(w.shape),
                w.dtype,
                tuple(s.shape) if isinstance(s, torch.Tensor) else None,
                bool(getattr(w, "is_shuffled", False)),
            )
            seen.setdefault(key, mod)
    return list(seen.values())


def _warm_linears(
    layers: list[torch.nn.Module], sizes: list[int], device, dbg=None
) -> int:
    calls = 0
    for li, layer in enumerate(layers):
        if dbg is not None:
            dbg(f"linear {li}/{len(layers)} k={getattr(layer, 'input_size', '?')}")
        k = int(getattr(layer, "input_size_per_partition", layer.input_size))
        x = torch.randn(sizes[-1], k, dtype=torch.bfloat16, device=device) * 0.1
        for m in sorted(sizes, reverse=True):
            try:
                layer.quant_method.apply(layer, x[:m], bias=None)
            except Exception as e:
                logger.debug("prefill warm-up skips %s: %s", type(layer).__name__, e)
                continue
            calls += 1
    return calls


def _warm_wo_a(models: list[torch.nn.Module], sizes: list[int], device) -> int:
    """The stock grouped MXFP8 wo_a is not a `LinearBase.apply`."""
    from vllm.platforms import current_platform
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    seen: set[tuple] = set()
    calls = 0
    for model in models:
        for mod in model.modules():
            wo_a = getattr(mod, "wo_a", None)
            groups = getattr(mod, "n_local_groups", None)
            rank = getattr(mod, "o_lora_rank", None)
            w = getattr(wo_a, "weight", None)
            if not isinstance(w, torch.Tensor) or not groups or not rank:
                continue
            key = (tuple(w.shape), w.dtype, groups, rank)
            if w.element_size() != 1 or key in seen:
                continue
            seen.add(key)
            width = groups * w.shape[1]
            a = torch.zeros(
                sizes[-1], width, dtype=current_platform.fp8_dtype(), device=device
            )
            s = torch.full(
                (sizes[-1], width // 32), 127, dtype=torch.uint8, device=device
            )
            for m in sorted(sizes, reverse=True):
                rocm_mxfp8_wo_a_bmm(a[:m], s[:m], wo_a, groups, rank)
                calls += 1
    return calls


def reserve_serving_transient(worker: "Worker") -> None:
    if not akr_hooks.loaded:
        return
    kv_cache = getattr(worker.model_runner, "extensible_kv_cache", None)
    gib = worker.vllm_config.kernel_config.amd_kernels.serving_transient_gib
    floor = int(gib * (1 << 30))
    if kv_cache is None or floor <= kv_cache.torch_reserve_growth_bytes:
        return
    kv_cache.torch_reserve_growth_bytes = floor
    logger.info(
        "amd_kernels: KV cache sizing keeps %.1f GiB free for serving transients",
        gib,
    )


@torch.inference_mode()
def prefill_warmup(worker: "Worker") -> None:
    if (
        not akr_hooks.loaded
        or not worker.vllm_config.kernel_config.amd_kernels.prefill_warmup
    ):
        return
    runner = worker.model_runner
    max_m = worker.scheduler_config.max_num_batched_tokens
    floor = worker.vllm_config.compilation_config.max_cudagraph_capture_size or 0
    start = time.perf_counter()
    models = [worker.get_model()]
    draft = worker.get_draft_model()
    if draft is not None:
        models.append(draft)
    layers = _linear_groups(models)
    sizes = gemm_sizes(max_m, floor)
    rank = worker.vllm_config.parallel_config.data_parallel_rank
    snap_dir = os.environ.get("AKR_MEM_SNAPSHOT_DIR")
    if snap_dir:
        torch.cuda.memory._record_memory_history(max_entries=300000)
    sampler = _FreeSampler(worker.device)

    def dbg(tag: str) -> None:
        torch.accelerator.synchronize()
        _dbg_mem(tag, rank, sampler, start)

    torch.cuda.reset_peak_memory_stats()
    dbg(f"start sizes={len(sizes)} layers={len(layers)}")
    calls = 0
    try:
        if sizes:
            calls = _warm_linears(layers, sizes, worker.device, dbg)
            dbg("linears done")
            calls += _warm_wo_a(models, sizes, worker.device)
            dbg("wo_a done")
        torch.accelerator.synchronize()
        gemm_end = time.perf_counter()
        steps = model_sizes(max_m, floor)
        for n in steps:
            runner._dummy_run(
                n, skip_eplb=True, randomize_inputs=worker.randomize_dummy_inputs
            )
            dbg(f"model step {n}")
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        dbg("end (after empty_cache)")
    except Exception:
        if snap_dir:
            torch.cuda.memory._dump_snapshot(f"{snap_dir}/dp{rank}_oom.pickle")
        logger.exception("AKRMEM dp%d prefill warm-up failed", rank)
        raise
    finally:
        sampler.stop.set()
        if snap_dir:
            torch.cuda.memory._dump_snapshot(f"{snap_dir}/dp{rank}_end.pickle")
            torch.cuda.memory._record_memory_history(enabled=None)
    logger.info(
        "amd_kernels prefill warm-up: %d GEMM calls (%d linear groups, %d M "
        "buckets) in %.1fs, model steps %s in %.1fs",
        calls,
        len(layers),
        len(sizes),
        gemm_end - start,
        steps,
        time.perf_counter() - gemm_end,
    )
