# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Share one full-head SSD selection among the workers of a TP group."""

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

logger = init_logger(__name__)


def _selected_starts(context: dict[str, Any], row: int) -> list[int]:
    """Translate native RPC candidate IDs into logical chunk starts."""
    count = int(context["aissd_candidate_count"][row])
    ids = context["aissd_candidate_chunk_ids"][row, :count].tolist()
    starts = context["aissd_candidate_token_start"][row, :count].tolist()
    length = int(context["aissd_rpc_selected_chunk_lens"][row])
    selected = context["aissd_rpc_selected_chunk_ids"][row, :length].tolist()
    if not selected or len(set(selected)) != len(selected):
        raise RuntimeError("SSD returned empty or duplicate selected chunk IDs")
    by_id = dict(zip(ids, starts, strict=True))
    return [by_id[chunk_id] for chunk_id in selected]


def _apply_to_local_blocks(
    context: dict[str, Any], row: int, starts: list[int]
) -> None:
    """Use this worker's slot mapping to build its sparse attention tables."""
    block_size = int(context["block_size"])
    chunk_size = int(context["chunk_size"])
    slot_map = context["slot_mapping_table"][row]
    offsets = torch.tensor(
        [
            start + offset
            for start in starts
            for offset in range(0, chunk_size, block_size)
        ],
        dtype=torch.long,
        device=slot_map.device,
    )
    slots = slot_map.index_select(0, offsets).tolist()
    if any(slot < 0 or slot % block_size for slot in slots):
        raise RuntimeError("SSD selection maps to an invalid local KV slot")
    remote = [slot // block_size for slot in slots]
    local_count = int(context["local_block_lens"][row])
    local_tokens = int(context["local_token_lens"][row])
    local = context["local_block_table"][row, :local_count].tolist()
    block_table = remote + local
    selected_table = context["selected_block_table"]
    fa_table = context["fa_block_table"]
    if (
        len(block_table) > fa_table.shape[1]
        or len(remote) > selected_table.shape[1]
        or len(set(block_table)) != len(block_table)
        or any(block < 0 for block in local)
        or (local_tokens + block_size - 1) // block_size != local_count
    ):
        raise RuntimeError("Invalid selected or local block table for SSD Sparse KV TP")

    blocks = torch.tensor(block_table, dtype=fa_table.dtype, device=fa_table.device)
    selected_table[row].fill_(-1)
    selected_table[row, : len(remote)].copy_(blocks[: len(remote)])
    context["selected_block_lens"][row] = len(remote)
    context["selected_ready_flags"][row] = 1
    fa_table[row].zero_()
    fa_table[row, : len(block_table)].copy_(blocks)
    context["fa_block_lens"][row] = len(block_table)
    context["fa_seq_lens"][row] = len(remote) * block_size + local_tokens


def run_tp_ssd_selector(
    tp: "GroupCoordinator",
    query: torch.Tensor,
    context: dict[str, Any],
    select_on_leader: Callable[[torch.Tensor], None],
    *,
    layer_id: int | None = None,
) -> list[list[int]]:
    """Select chunks on an F layer or reuse its selection on an S layer.

    Gather Q across ranks and have rank 0 share chunk starts in sparse row
    order. Followers map them to their local KV pages. With a static layer
    policy, these tables stay valid until the next F layer or model step.
    The current layer still attends to its own KV.
    """
    query_rows = context["aissd_tp_query_rows"]
    request_ids = context["req_ids"]
    if (
        query.ndim != 3
        or query.shape[0] != context["aissd_tp_num_tokens"]
        or not query_rows
        or len(query_rows) != len(request_ids)
    ):
        raise RuntimeError("SSD Sparse KV TP query does not match the model batch")

    selection_key = None
    if context.get("aissd_selector_layer_reuse"):
        source_layers = context["aissd_indexcache_source_layers"]
        if layer_id is None or not 0 <= layer_id < len(source_layers):
            raise RuntimeError("SSD Sparse KV TP needs a valid static layer policy")
        source_layer_id = source_layers[layer_id]
        selection_key = (
            context["context_generation"],
            source_layer_id,
            tuple(zip(request_ids, context["aissd_tp_decode_steps"], strict=True)),
        )
        if source_layer_id != layer_id:
            cached = context.get("aissd_tp_layer_selection")
            if cached is None or cached[0] != selection_key:
                raise RuntimeError(
                    f"SSD Sparse KV TP layer {layer_id} needs the current step's "
                    f"selection from F layer {source_layer_id}"
                )
            return cached[1]

    if len(query_rows) != query.shape[0]:
        indices = torch.tensor(query_rows, dtype=torch.long, device=query.device)
        query = query.index_select(0, indices)

    # PyTorch process groups can fill collective output buffers from a
    # background thread. Allocate normal tensors for those writes.
    with torch.inference_mode(False):
        full_query = tp.all_gather(query.contiguous(), dim=-2)

    result: tuple[list[list[int]], str | None] | None = None
    if tp.rank_in_group == 0:
        try:
            select_on_leader(full_query)
            result = (
                [_selected_starts(context, row) for row in range(len(request_ids))],
                None,
            )
        except Exception as exc:
            logger.exception("TP rank 0 failed to select SSD KV chunks")
            result = ([], str(exc))
    with torch.inference_mode(False):
        starts_by_request, error = tp.broadcast_object(result)
    if error is not None:
        raise RuntimeError(f"SSD Sparse KV TP selection failed on rank 0: {error}")

    error = None
    chunk_size = int(context["chunk_size"])
    try:
        for row, (starts, prefix) in enumerate(
            zip(starts_by_request, context["aissd_tp_prefix_tokens"], strict=True)
        ):
            if any(
                start < 0 or start % chunk_size or start + chunk_size > prefix
                for start in starts
            ):
                raise RuntimeError(
                    f"SSD selection falls outside request {request_ids[row]}'s prefix"
                )
            if tp.rank_in_group != 0:
                _apply_to_local_blocks(context, row, starts)
    except Exception as exc:
        logger.exception(
            "TP rank %d failed to apply SSD KV selection", tp.rank_in_group
        )
        error = str(exc)
    errors: list[str | None] = [None] * tp.world_size
    with torch.inference_mode(False):
        dist.all_gather_object(errors, error, group=tp.cpu_group)
    for rank, error in enumerate(errors):
        if error is not None:
            raise RuntimeError(
                f"SSD Sparse KV TP block mapping failed on rank {rank}: {error}"
            )
    selected_chunks = tuple(map(len, starts_by_request))
    blocks_per_chunk = chunk_size // int(context["block_size"])
    selected_blocks = tuple(count * blocks_per_chunk for count in selected_chunks)
    context.update(
        host_selected_blocks=sum(selected_blocks),
        host_selected_blocks_per_req=selected_blocks,
        host_selected_chunks=sum(selected_chunks),
        host_selected_chunks_per_req=selected_chunks,
        host_selected_blocks_source="tp_selected_chunks",
    )
    if selection_key is not None:
        context["aissd_tp_layer_selection"] = (selection_key, starts_by_request)
    return starts_by_request


def build_tp_attention_metadata(
    metadata: "FlashAttentionMetadata", context: dict[str, Any]
) -> "FlashAttentionMetadata":
    """Substitute compact block tables for sparse decode rows in model order."""
    rows = context["aissd_tp_batch_rows"]
    sparse_table = context["fa_block_table"][: len(rows)]
    sparse_lens = context["fa_seq_lens"][: len(rows)]
    if len(rows) == metadata.seq_lens.numel():
        return replace(
            metadata,
            block_table=sparse_table,
            seq_lens=sparse_lens,
            max_seq_len=context["fa_max_seq_len"],
            scheduler_metadata=None,
            max_num_splits=0,
            causal=False,
        )

    # Each sparse row has a single query at the end of its compacted KV.
    # The dense causal mask therefore admits all of its selected and tail KV.
    indices = torch.tensor(rows, dtype=torch.long, device=sparse_table.device)
    block_table = metadata.block_table.clone()
    width = min(block_table.shape[1], sparse_table.shape[1])
    block_table[:, :width].index_copy_(0, indices, sparse_table[:, :width])
    seq_lens = metadata.seq_lens.clone()
    seq_lens.index_copy_(0, indices, sparse_lens)
    return replace(
        metadata,
        block_table=block_table,
        seq_lens=seq_lens,
        scheduler_metadata=None,
        max_num_splits=0,
    )
