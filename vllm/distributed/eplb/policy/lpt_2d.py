# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-objective LPT expert placement (`eplb_config.policy="lpt_2d"`).

Balances the expert load of decode steps and of prefill-carrying steps as two
separate objectives, because a step waits for its slowest rank and the two kinds
of step load the experts differently: a placement balanced on their sum can
still leave either kind unbalanced. Per layer, `V [2, E]` holds each kind's
normalised load:

1. Replicas: each extra slot goes to the expert with the largest
   `max_k V[k, e] / nrep[e]`, at most one replica per rank.
2. Placement: replicas in descending per-replica load, each to the rank with a
   free slot and no replica of that expert that minimises
   `max_k (load[rank, k] + V[k, e] / nrep[e])` (ties: smaller sum, lower rank).
3. A layer keeps its old placement unless the new one lowers its two-objective
   imbalance by `min_improvement`; an expert that stays on a rank keeps its slot.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, EplbStats


@dataclass(slots=True)
class PhasedEplbStats(EplbStats):
    """`EplbStats` plus the share of the load window from prefill-carrying steps."""

    prefill_expert_load_window: torch.Tensor
    """`[layers, num_logical_experts]` load of the window's steps that scheduled
    prefill tokens on their rank; the rest of `global_expert_load_window` is
    decode load."""


def _normalise(v: np.ndarray) -> np.ndarray:
    total = v.sum(1, keepdims=True)
    return np.where(total > 0, v / np.where(total > 0, total, 1), 1.0 / v.shape[1])


def _replicate(V: np.ndarray, num_slots: int, num_ranks: int) -> np.ndarray:
    num_experts = V.shape[1]
    peak = V.max(0)
    nrep = np.ones(num_experts, dtype=np.int64)
    for _ in range(num_slots - num_experts):
        share = np.where(nrep < num_ranks, peak / nrep, -1.0)
        nrep[int(np.argmax(share))] += 1
    return nrep


def _place(V: np.ndarray, nrep: np.ndarray, slots: int, num_ranks: int) -> list[set]:
    peak = V.max(0)
    order = sorted(
        (-peak[e] / nrep[e], e) for e in range(V.shape[1]) for _ in range(nrep[e])
    )
    load = np.zeros((num_ranks, V.shape[0]))
    held: list[set] = [set() for _ in range(num_ranks)]
    for _, e in order:
        w = V[:, e] / nrep[e]
        cand = (load + w).max(1) + 1e-12 * (load + w).sum(1)
        for r in range(num_ranks):
            if len(held[r]) >= slots or e in held[r]:
                cand[r] = np.inf
        r = int(np.argmin(cand))
        held[r].add(e)
        load[r] += w
    return held


def _imbalance(V: np.ndarray, p2l: np.ndarray, num_ranks: int) -> float:
    """Largest max/mean rank load over the objectives of one layer."""
    nrep = np.bincount(p2l, minlength=V.shape[1])
    per_slot = V[:, p2l] / nrep[p2l]
    per_rank = per_slot.reshape(V.shape[0], num_ranks, -1).sum(2)
    mean = per_rank.mean(1)
    return float((per_rank.max(1) / np.where(mean > 0, mean, 1)).max())


def _keep_slots(held: list[set], old: np.ndarray, slots: int) -> np.ndarray:
    """Slot order of `held` that leaves each expert staying on a rank in its
    old slot."""
    out: list[int] = []
    for r, experts in enumerate(held):
        row: list[int | None] = []
        kept: set[int] = set()
        for e in old[r * slots : (r + 1) * slots].tolist():
            stays = e in experts and e not in kept
            row.append(e if stays else None)
            if stays:
                kept.add(e)
        rest = iter(sorted(experts - kept))
        out.extend(e if e is not None else next(rest) for e in row)
    return np.array(out, dtype=np.int64)


class Lpt2dEplbPolicy(AbstractEplbPolicy):
    min_improvement: float = 0.02
    """A layer moves only if its two-objective imbalance drops by this fraction."""

    gates_layers = True
    """The policy keeps the layers without a material gain itself."""

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total = stats.global_expert_load_window.double().numpy()
        if isinstance(stats, PhasedEplbStats):
            prefill = stats.prefill_expert_load_window.double().numpy()
        else:
            prefill = np.zeros_like(total)
        decode = total - prefill
        num_ranks = stats.num_gpus
        num_experts = total.shape[1]
        if stats.num_replicas % num_ranks or stats.num_replicas < num_experts:
            raise ValueError(
                f"{stats.num_replicas} physical experts do not split over "
                f"{num_ranks} ranks for {num_experts} logical experts"
            )
        slots = stats.num_replicas // num_ranks
        old = (
            None
            if old_global_expert_indices is None
            else old_global_expert_indices.numpy().astype(np.int64)
        )
        rows = []
        for layer in range(total.shape[0]):
            V = _normalise(np.stack([decode[layer], prefill[layer]]))
            held = _place(
                V, _replicate(V, stats.num_replicas, num_ranks), slots, num_ranks
            )
            if old is None or bool((old[layer] < 0).any()):
                rows.append(
                    np.array([e for h in held for e in sorted(h)], dtype=np.int64)
                )
                continue
            new = _keep_slots(held, old[layer], slots)
            before = _imbalance(V, old[layer], num_ranks)
            after = _imbalance(V, new, num_ranks)
            gain = (before - after) / before if before > 0 else 0.0
            rows.append(new if gain >= self.min_improvement else old[layer])
        return torch.from_numpy(np.stack(rows))
