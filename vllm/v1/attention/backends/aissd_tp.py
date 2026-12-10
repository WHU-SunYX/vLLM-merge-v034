# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Share one full-head SSD selection among the workers of a TP group."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

logger = init_logger(__name__)


# The row tensors passed between active_reqs and layer_id in the native ABI.
NATIVE_SELECTOR_ROW_TENSORS = (
    "req_token_lens",
    "req_lmcache_cached_tokens",
    "aissd_candidate_count",
    "aissd_candidate_chunk_ids",
    "aissd_candidate_block_ids",
    "aissd_candidate_block_lens",
    "aissd_candidate_token_start",
    "aissd_candidate_token_end",
    "aissd_candidate_dtype",
    "aissd_candidate_fmt",
    "aissd_candidate_ndim",
    "aissd_candidate_shape",
    "aissd_candidate_extent_count",
    "aissd_candidate_extent_lba",
    "aissd_candidate_extent_bytes",
    "local_block_table",
    "local_block_lens",
    "local_token_lens",
    "selected_block_table",
    "selected_block_lens",
    "selected_ready_flags",
    "fa_block_table",
    "fa_block_lens",
    "fa_seq_lens",
    "aissd_rpc_selected_chunk_ids",
    "aissd_rpc_selected_chunk_lens",
)


@dataclass(frozen=True)
class _TokenAnchor:
    step: int
    candidate_signature: int
    query: torch.Tensor
    chunk_starts: tuple[int, ...]


@dataclass(frozen=True)
class TPTokenSelection:
    """Rank 0's selection in original sparse row order and pending anchors."""

    chunk_starts: list[list[int]]
    fresh_anchors: dict[tuple[str, int], _TokenAnchor]
    reused_from_steps: tuple[int | None, ...]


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


def select_tp_tokens(
    query: torch.Tensor,
    context: dict[str, Any],
    layer_id: int,
    candidate_signatures: tuple[int, ...],
    select: Callable[[torch.Tensor, dict[str, Any]], None],
    query_matches: Callable[[torch.Tensor, torch.Tensor], bool],
    max_staleness: int,
) -> TPTokenSelection:
    """Use per-request anchors and send only misses to the rank 0 selector.

    A refresh produces a new anchor from its SSD result. Reuse leaves the
    previous anchor's query and step intact, so age measures tokens since the
    last real selection. Anchors are committed after the TP mapping succeeds.
    """
    req_ids = context["req_ids"]
    decode_steps = context["aissd_tp_decode_steps"]
    anchors = context.get("aissd_tp_token_anchors", {})
    if len(candidate_signatures) != len(req_ids):
        candidate_signatures = (0,) * len(req_ids)

    chunk_starts: list[list[int]] = [[] for _ in req_ids]
    reused_from: list[int | None] = [None] * len(req_ids)
    misses: list[int] = []
    for row, (req_id, step, signature) in enumerate(
        zip(req_ids, decode_steps, candidate_signatures, strict=True)
    ):
        anchor = anchors.get((req_id, layer_id))
        if (
            anchor is not None
            and signature != 0
            and signature == anchor.candidate_signature
            and 0 < step - anchor.step < max_staleness
            and query_matches(query[row : row + 1], anchor.query)
        ):
            chunk_starts[row] = list(anchor.chunk_starts)
            reused_from[row] = anchor.step
        else:
            misses.append(row)

    fresh_anchors: dict[tuple[str, int], _TokenAnchor] = {}
    if not misses:
        return TPTokenSelection(chunk_starts, fresh_anchors, tuple(reused_from))

    selection_context = context
    miss_query = query
    if len(misses) < len(req_ids):
        host_indices = torch.tensor(misses, dtype=torch.long, device="cpu")
        device_indices = host_indices.to(query.device)
        selection_context = context.copy()
        for name in NATIVE_SELECTOR_ROW_TENSORS:
            table = context[name]
            indices = host_indices if table.device.type == "cpu" else device_indices
            selection_context[name] = table.index_select(0, indices)
        selection_context["active_reqs"] = torch.full_like(
            context["active_reqs"], len(misses)
        )
        miss_query = query.index_select(0, device_indices)

    select(miss_query, selection_context)
    for selected_row, row in enumerate(misses):
        starts = _selected_starts(selection_context, selected_row)
        chunk_starts[row] = starts
        fresh_anchors[req_ids[row], layer_id] = _TokenAnchor(
            decode_steps[row],
            candidate_signatures[row],
            query[row : row + 1].detach().clone(),
            tuple(starts),
        )
    return TPTokenSelection(chunk_starts, fresh_anchors, tuple(reused_from))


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


def _tp_query_rows(query: torch.Tensor, context: dict[str, Any]) -> tuple[int, ...]:
    rows = context["aissd_tp_query_rows"]
    if (
        query.ndim != 3
        or query.shape[0] != context["aissd_tp_num_tokens"]
        or not rows
        or len(rows) != len(context["req_ids"])
    ):
        raise RuntimeError("SSD Sparse KV TP query does not match the model batch")
    return rows


def _select_tp_queries(query: torch.Tensor, rows: tuple[int, ...]) -> torch.Tensor:
    if len(rows) == query.shape[0]:
        return query
    indices = torch.tensor(rows, dtype=torch.long, device=query.device)
    return query.index_select(0, indices)


def gather_tp_coarse_scores(
    tp: "GroupCoordinator",
    query: torch.Tensor,
    context: dict[str, Any],
    score_locally: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor | None:
    """Assemble per-chunk Top-M values for the TP leader.

    The callback sees only sparse query rows, in request order. The group
    agrees on row identity and reports local errors before taking part in
    the tensor gather.
    """
    rows = context["aissd_tp_coarse_rows"]
    signature = (
        context["context_generation"],
        tuple(context["req_ids"]),
        context["aissd_tp_decode_steps"],
        rows,
    )
    scores = None
    error = None
    try:
        scores = score_locally(
            _select_tp_queries(query, _tp_query_rows(query, context))
        )
        if (
            scores.ndim != 2
            or scores.shape[0] != sum(n for _, n in rows)
            or scores.shape[1] == 0
            or scores.device != query.device
            or scores.dtype != torch.float32
        ):
            raise RuntimeError("Invalid local TP PQ score tensor")
    except Exception as exc:
        logger.exception("TP rank %d failed to score PQ chunks", tp.rank_in_group)
        scores = None
        error = str(exc)

    shape = tuple(scores.shape) if scores is not None else None
    status = (signature, shape, error)
    peer_statuses: list[Any] = [None] * tp.world_size
    with torch.inference_mode(False):
        dist.all_gather_object(peer_statuses, status, group=tp.cpu_group)
        for rank, (_, _, peer_error) in enumerate(peer_statuses):
            if peer_error is not None:
                raise RuntimeError(f"TP PQ scoring failed on rank {rank}: {peer_error}")
        if any(peer[:2] != status[:2] for peer in peer_statuses):
            raise RuntimeError("TP ranks disagree on PQ score rows")
        assert scores is not None
        # Use the same device collective that assembles the full TP query.
        gathered = tp.all_gather(scores.contiguous(), dim=-1)
    return gathered if tp.rank_in_group == 0 else None


def run_tp_ssd_selector(
    tp: "GroupCoordinator",
    query: torch.Tensor,
    context: dict[str, Any],
    select_on_leader: Callable[[torch.Tensor], TPTokenSelection | None],
    *,
    layer_id: int | None = None,
    refill: Callable[[list[list[int]]], None] | None = None,
) -> list[list[int]]:
    """Select chunks on an F layer or reuse its selection on an S layer.

    Gather Q across ranks and have rank 0 share chunk starts in sparse row
    order. Followers map them to their local KV pages. With a static layer
    policy, these tables stay valid until the next F layer or model step.
    The current layer still attends to its own KV.

    When the leader returns a token selection with reuse hits, all ranks map
    the combined hit and miss results to their current local KV pages.
    With residency, each worker uses refill to build its own layer's tables
    from the logical chunk starts after the original pages have been released.
    """
    query_rows = _tp_query_rows(query, context)
    request_ids = context["req_ids"]

    selection_key = None
    if context.get("aissd_selector_layer_reuse"):
        if refill is not None:
            raise RuntimeError("Resident TP selection requires per-layer SSD selection")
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

    query = _select_tp_queries(query, query_rows)

    # PyTorch process groups can fill collective output buffers from a
    # background thread. Allocate normal tensors for those writes.
    with torch.inference_mode(False):
        full_query = tp.all_gather(query.contiguous(), dim=-2)

    result: tuple[list[list[int]], str | None] | None = None
    token_selection = None
    if tp.rank_in_group == 0:
        try:
            token_selection = select_on_leader(full_query)
            starts = (
                [_selected_starts(context, row) for row in range(len(request_ids))]
                if token_selection is None
                else token_selection.chunk_starts
            )
            result = (starts, None)
        except Exception as exc:
            logger.exception("TP rank 0 failed to select SSD KV chunks")
            result = ([], str(exc))
    with torch.inference_mode(False):
        starts_by_request, error = tp.broadcast_object(result)
    if error is not None:
        raise RuntimeError(f"SSD Sparse KV TP selection failed on rank 0: {error}")

    error = None
    chunk_size = int(context["chunk_size"])
    remap_locally = tp.rank_in_group != 0 or (
        token_selection is not None
        and any(step is not None for step in token_selection.reused_from_steps)
    )
    refill_started = None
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
            if refill is None and remap_locally:
                _apply_to_local_blocks(context, row, starts)
        if refill is not None:
            refill_started = perf_counter()
            refill(starts_by_request)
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
    if refill_started is not None:
        context["sparse_selected_load_wall_ms"] = (
            perf_counter() - refill_started
        ) * 1000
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
    if token_selection is not None:
        context.setdefault("aissd_tp_token_anchors", {}).update(
            token_selection.fresh_anchors
        )
        context["aissd_tp_token_reused_from"] = token_selection.reused_from_steps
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
