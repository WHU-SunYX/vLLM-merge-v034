# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.parallel_state import GroupCoordinator
from vllm.v1.attention.backends.aissd_tp import gather_tp_coarse_scores


def _coarse_scores_worker(rank: int, world_size: int, rendezvous: str) -> None:
    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    tp = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=rank,
        torch_distributed_backend="nccl",
        use_device_communicator=True,
        group_name="aissd_tp_cuda_test",
    )
    try:
        with torch.inference_mode():
            chunks, top_m = 504, 8
            query = torch.zeros((1, 10, 128), dtype=torch.bfloat16, device=tp.device)
            per_rank = torch.arange(
                chunks * world_size * top_m, dtype=torch.float32, device=tp.device
            ).reshape(chunks, world_size, top_m)
            context = {
                "context_generation": 1,
                "req_ids": ("warm",),
                "aissd_tp_decode_steps": (0,),
                "aissd_tp_coarse_rows": ((0, chunks),),
                "aissd_tp_query_rows": (0,),
                "aissd_tp_num_tokens": 1,
            }
            scores = gather_tp_coarse_scores(
                tp, query, context, lambda _: per_rank[:, rank]
            )
            if rank == 0:
                assert scores is not None
                assert torch.equal(scores, per_rank.flatten(1))
            else:
                assert scores is None
            torch.accelerator.synchronize()
    finally:
        tp.destroy()
        dist.destroy_process_group()


@pytest.mark.distributed
@pytest.mark.skipif(
    torch.version.cuda is None or torch.cuda.device_count() < 4,
    reason="Requires four CUDA GPUs.",
)
def test_tp_coarse_scores_nccl(tmp_path: Path) -> None:
    """Preserve the chunk and rank order on the CUDA decode collective."""
    mp.spawn(
        _coarse_scores_worker,
        args=(4, f"file://{tmp_path / 'tp_coarse_rendezvous'}"),
        nprocs=4,
    )
