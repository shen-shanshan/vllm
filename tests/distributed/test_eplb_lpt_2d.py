# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.distributed.eplb.policy import (
    EPLB_POLICIES,
    DefaultEplbPolicy,
    EplbStats,
    Lpt2dEplbPolicy,
    PhasedEplbStats,
)

NUM_RANKS = 4
NUM_EXPERTS = 16


def _stats(decode: torch.Tensor, prefill: torch.Tensor, num_replicas: int):
    return PhasedEplbStats(
        global_expert_load_window=decode + prefill,
        num_replicas=num_replicas,
        num_groups=1,
        num_nodes=1,
        num_gpus=NUM_RANKS,
        prefill_expert_load_window=prefill,
    )


def _rank_loads(load: torch.Tensor, p2l: torch.Tensor) -> np.ndarray:
    """`[layers, ranks]` load of each rank, replicas splitting evenly."""
    out = []
    for layer in range(p2l.shape[0]):
        row = p2l[layer]
        nrep = torch.bincount(row, minlength=load.shape[1]).double()
        per_slot = load[layer, row].double() / nrep[row]
        out.append(per_slot.view(NUM_RANKS, -1).sum(1).numpy())
    return np.stack(out)


def _imbalance(load: torch.Tensor, p2l: torch.Tensor) -> float:
    r = _rank_loads(load, p2l)
    return float((r.max(1) / r.mean(1)).max())


def _two_phase_load(seed: int = 0):
    """Decode and prefill heat different experts."""
    g = torch.Generator().manual_seed(seed)
    decode = torch.rand(2, NUM_EXPERTS, generator=g) * 10
    prefill = torch.rand(2, NUM_EXPERTS, generator=g) * 10
    decode[:, :4] += 100
    prefill[:, -4:] += 300
    return decode, prefill


def test_registered():
    assert EPLB_POLICIES["lpt_2d"] is Lpt2dEplbPolicy


@pytest.mark.parametrize("num_redundant", [0, 4])
def test_valid_placement(num_redundant: int):
    decode, prefill = _two_phase_load()
    num_replicas = NUM_EXPERTS + num_redundant
    p2l = Lpt2dEplbPolicy().rebalance_experts(_stats(decode, prefill, num_replicas))
    assert p2l.shape == (2, num_replicas)
    slots = num_replicas // NUM_RANKS
    for row in p2l:
        assert set(row.tolist()) == set(range(NUM_EXPERTS))
        for r in range(NUM_RANKS):
            on_rank = row[r * slots : (r + 1) * slots].tolist()
            assert len(set(on_rank)) == slots, "an expert twice on one rank"


def test_balances_each_phase_better_than_the_sum():
    decode, prefill = _two_phase_load()
    num_replicas = NUM_EXPERTS + 4
    lpt = Lpt2dEplbPolicy().rebalance_experts(_stats(decode, prefill, num_replicas))
    default = DefaultEplbPolicy().rebalance_experts(
        EplbStats(decode + prefill, num_replicas, 1, 1, NUM_RANKS)
    )
    worst_lpt = max(_imbalance(decode, lpt), _imbalance(prefill, lpt))
    worst_default = max(_imbalance(decode, default), _imbalance(prefill, default))
    assert worst_lpt < worst_default


def test_keeps_layers_without_gain_and_slots_of_staying_experts():
    decode, prefill = _two_phase_load()
    num_replicas = NUM_EXPERTS + 4
    policy = Lpt2dEplbPolicy()
    first = policy.rebalance_experts(_stats(decode, prefill, num_replicas))
    # Same load again: nothing to gain, every layer stays as it is.
    again = policy.rebalance_experts(_stats(decode, prefill, num_replicas), first)
    assert torch.equal(again, first)

    # From an unbalanced start, an expert the new placement leaves on its
    # rank keeps its slot.
    old = torch.arange(num_replicas).remainder(NUM_EXPERTS).repeat(2, 1)
    new = policy.rebalance_experts(_stats(decode, prefill, num_replicas), old)
    slots = num_replicas // NUM_RANKS
    for layer in range(2):
        for r in range(NUM_RANKS):
            span = slice(r * slots, (r + 1) * slots)
            stays = set(new[layer, span].tolist()) & set(old[layer, span].tolist())
            for p in range(span.start, span.stop):
                if int(old[layer, p]) in stays:
                    assert new[layer, p] == old[layer, p]


def test_plain_stats_fall_back_to_one_objective():
    decode, _ = _two_phase_load()
    p2l = Lpt2dEplbPolicy().rebalance_experts(
        EplbStats(decode, NUM_EXPERTS, 1, 1, NUM_RANKS)
    )
    r = _rank_loads(decode, p2l)
    assert float((r.max(1) / r.mean(1)).max()) < 1.2
