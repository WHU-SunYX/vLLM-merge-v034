# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.parallel_state import GroupCoordinator
from vllm.v1.attention.backends.aissd_tp import (
    NATIVE_SELECTOR_ROW_TENSORS,
    build_tp_attention_metadata,
    gather_tp_coarse_scores,
    run_tp_ssd_selector,
    select_tp_tokens,
)

pytestmark = pytest.mark.cpu_test


def _run_workers(rank: int, tp_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=tp_size,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    tp = GroupCoordinator(
        group_ranks=[list(range(tp_size))],
        local_rank=rank,
        torch_distributed_backend="gloo",
        use_device_communicator=True,
        use_message_queue_broadcaster=True,
        group_name="aissd_tp_test",
    )
    try:
        _check_worker_selection(tp, rank, tp_size)
        _check_mixed_worker_selection(tp, rank, tp_size)
    finally:
        tp.destroy()
        dist.destroy_process_group()


@torch.inference_mode()
def _check_worker_selection(tp: GroupCoordinator, rank: int, tp_size: int) -> None:
    block_offset = rank * 32
    prefix_blocks = torch.tensor([[11, 3, 17, 2, 10, 4]]) + block_offset
    slot_map = (prefix_blocks.unsqueeze(-1) * 2 + torch.arange(2)).reshape(1, -1)
    tail = torch.tensor([[21, 22]], dtype=torch.int32) + block_offset
    fa_blocks = torch.tensor([[10, 4, 11, 3, 21, 22]]) + block_offset
    context = {
        "block_size": 2,
        "chunk_size": 4,
        "req_ids": ["warm"],
        "aissd_tp_prefix_tokens": (12,),
        "aissd_tp_query_rows": (0,),
        "aissd_tp_num_tokens": 1,
        "slot_mapping_table": slot_map,
        "local_block_table": tail,
        "local_block_lens": torch.tensor([2], dtype=torch.int32),
        "local_token_lens": torch.tensor([3], dtype=torch.int32),
        "selected_block_table": torch.full((1, 6), -1, dtype=torch.int32),
        "selected_block_lens": torch.zeros(1, dtype=torch.int32),
        "selected_ready_flags": torch.zeros(1, dtype=torch.int32),
        "fa_block_table": torch.zeros((1, 6), dtype=torch.int32),
        "fa_block_lens": torch.zeros(1, dtype=torch.int32),
        "fa_seq_lens": torch.zeros(1, dtype=torch.int32),
    }
    calls = 0

    def fake_ssd_rpc(full_query: torch.Tensor) -> None:
        nonlocal calls
        calls += 1
        assert rank == 0
        assert torch.equal(
            full_query,
            torch.arange(tp_size * 4, dtype=torch.bfloat16).reshape(1, -1, 2),
        )
        context["aissd_candidate_count"] = torch.tensor([3], dtype=torch.int32)
        context["aissd_candidate_chunk_ids"] = torch.tensor([[7, 42, 8]])
        context["aissd_candidate_token_start"] = torch.tensor([[0, 4, 8]])
        context["aissd_rpc_selected_chunk_ids"] = torch.tensor([[8, 7]])
        context["aissd_rpc_selected_chunk_lens"] = torch.tensor([2])
        context["selected_block_table"][0, :4] = fa_blocks[0, :4]
        context["selected_block_lens"].fill_(4)
        context["selected_ready_flags"].fill_(1)
        context["fa_block_table"].copy_(fa_blocks)
        context["fa_block_lens"].fill_(6)
        context["fa_seq_lens"].fill_(11)

    query = torch.arange(rank * 4, rank * 4 + 4, dtype=torch.bfloat16).reshape(1, 2, 2)
    assert run_tp_ssd_selector(tp, query, context, fake_ssd_rpc) == [[8, 0]]
    assert calls == (1 if rank == 0 else 0)
    assert torch.equal(context["fa_block_table"], fa_blocks)
    assert torch.equal(context["selected_block_table"][0, :4], fa_blocks[0, :4])
    assert context["selected_ready_flags"].item() == 1
    assert context["selected_block_lens"].item() == 4
    assert context["fa_block_lens"].item() == 6
    assert context["fa_seq_lens"].item() == 11

    def failed_ssd_rpc(_: torch.Tensor) -> None:
        raise OSError("simulated SSD timeout")

    with pytest.raises(RuntimeError, match="rank 0: simulated SSD timeout"):
        run_tp_ssd_selector(tp, query, context, failed_ssd_rpc)

    if rank == 1:
        slot_map[0, 8] = -1
    with pytest.raises(RuntimeError, match="block mapping failed on rank 1"):
        run_tp_ssd_selector(tp, query, context, fake_ssd_rpc)

    # The original prefix now points to null pages. LMCache must receive
    # logical starts on every rank before attention uses the new hot pages.
    slot_map.zero_()
    hot = torch.tensor([[7, 9, 13, 14]]) + block_offset
    new_table = torch.cat((hot, tail), dim=1)

    def refill(starts: list[list[int]]) -> None:
        assert starts == [[8, 0]]
        context["selected_block_table"][0, :4] = hot[0]
        context["selected_block_lens"].fill_(4)
        context["selected_ready_flags"].fill_(1)
        context["fa_block_table"].copy_(new_table)
        context["fa_block_lens"].fill_(6)
        context["fa_seq_lens"].fill_(11)

    assert run_tp_ssd_selector(tp, query, context, fake_ssd_rpc, refill=refill) == [
        [8, 0]
    ]
    assert torch.equal(context["fa_block_table"], new_table)
    assert context["sparse_selected_load_wall_ms"] > 0

    def failed_refill(starts: list[list[int]]) -> None:
        if rank == 1:
            raise OSError("simulated GDS short read")
        refill(starts)

    with pytest.raises(RuntimeError, match="rank 1: simulated GDS short read"):
        run_tp_ssd_selector(tp, query, context, fake_ssd_rpc, refill=failed_refill)


@torch.inference_mode()
def _check_mixed_worker_selection(
    tp: GroupCoordinator, rank: int, tp_size: int
) -> None:
    # Each request has distinct Q, chunk IDs and KV pages. The dense prefill
    # occupies three token rows between two sparse rows in the model batch.
    query_rows = (0, *range(4, tp_size + 3))
    num_tokens = tp_size + 3
    full_q = (
        torch.arange(num_tokens * tp_size * 4)
        .reshape(num_tokens, tp_size, 2, 2)
        .to(torch.bfloat16)
    )
    row_offsets = torch.arange(tp_size, dtype=torch.int32)[:, None] * 32
    rank_offsets = row_offsets + rank * 256
    prefix = rank_offsets + torch.tensor([[3, 6, 11, 7]])
    tail = rank_offsets + 15
    selected = torch.cat((prefix[0:1, :2], prefix[1:, 2:]), dim=0)
    fa_blocks = torch.cat((selected, tail), dim=1)
    context = {
        "block_size": 2,
        "chunk_size": 4,
        "req_ids": [f"warm-{i}" for i in range(tp_size)],
        "aissd_tp_prefix_tokens": (8,) * tp_size,
        "aissd_tp_query_rows": query_rows,
        "aissd_tp_num_tokens": num_tokens,
        "slot_mapping_table": (prefix.unsqueeze(-1) * 2 + torch.arange(2)).reshape(
            tp_size, -1
        ),
        "local_block_table": tail,
        "local_block_lens": torch.ones(tp_size, dtype=torch.int32),
        "local_token_lens": torch.arange(tp_size, dtype=torch.int32) % 2 + 1,
        "selected_block_table": torch.full((tp_size, 3), -1, dtype=torch.int32),
        "selected_block_lens": torch.zeros(tp_size, dtype=torch.int32),
        "selected_ready_flags": torch.zeros(tp_size, dtype=torch.int32),
        "fa_block_table": torch.zeros((tp_size, 3), dtype=torch.int32),
        "fa_block_lens": torch.zeros(tp_size, dtype=torch.int32),
        "fa_seq_lens": torch.zeros(tp_size, dtype=torch.int32),
        "fa_max_seq_len": 6,
    }
    calls = 0

    def fake_ssd_rpc(query: torch.Tensor) -> None:
        nonlocal calls
        calls += 1
        assert rank == 0
        assert torch.equal(query, full_q[list(query_rows)].flatten(1, 2))
        context["aissd_candidate_count"] = torch.full((tp_size,), 2)
        context["aissd_candidate_chunk_ids"] = row_offsets + torch.tensor([[6, 9]])
        context["aissd_candidate_token_start"] = torch.tensor([[0, 4]]).repeat(
            tp_size, 1
        )
        chosen = row_offsets + 9
        chosen[0] = 6
        context["aissd_rpc_selected_chunk_ids"] = chosen
        context["aissd_rpc_selected_chunk_lens"] = torch.ones(tp_size)
        context["selected_block_table"][:, :2].copy_(selected)
        context["selected_block_lens"].fill_(2)
        context["selected_ready_flags"].fill_(1)
        context["fa_block_table"].copy_(fa_blocks)
        context["fa_block_lens"].fill_(3)
        context["fa_seq_lens"].copy_(context["local_token_lens"] + 4)

    query = full_q[:, rank]
    expected = [[0]] + [[4]] * (tp_size - 1)
    coarse_context = dict(
        context,
        context_generation=1,
        aissd_tp_decode_steps=tuple(range(tp_size)),
        aissd_tp_coarse_rows=((0, 1), (tp_size - 1, 1)),
    )

    def score_local(queries: torch.Tensor) -> torch.Tensor:
        # The three dense token rows must not change the sparse row order.
        assert torch.equal(queries, query[list(query_rows)])
        return queries[[0, tp_size - 1], 0].float().contiguous()

    gathered = gather_tp_coarse_scores(tp, query, coarse_context, score_local)
    if rank == 0:
        expected_scores = full_q[[0, num_tokens - 1], :, 0].flatten(1).float()
        assert torch.equal(gathered, expected_scores)
    else:
        assert gathered is None

    def fail_local(queries: torch.Tensor) -> torch.Tensor:
        if rank == 1:
            raise RuntimeError("missing PQ summary")
        return score_local(queries)

    with pytest.raises(RuntimeError, match="TP PQ scoring failed on rank 1"):
        gather_tp_coarse_scores(tp, query, coarse_context, fail_local)

    assert run_tp_ssd_selector(tp, query, context, fake_ssd_rpc) == expected
    assert torch.equal(context["fa_block_table"], fa_blocks)
    assert context["host_selected_blocks_per_req"] == (2,) * tp_size
    assert context["fa_seq_lens"].tolist() == [5 + i % 2 for i in range(tp_size)]

    context.update(
        context_generation=1,
        aissd_tp_decode_steps=tuple(range(tp_size)),
        aissd_selector_layer_reuse=True,
        aissd_indexcache_source_layers=(0, 0, 2, 2),
    )
    for full, shared in ((0, 1), (2, 3)):
        initial_calls = calls
        assert (
            run_tp_ssd_selector(tp, query, context, fake_ssd_rpc, layer_id=full)
            == expected
        )
        assert (
            run_tp_ssd_selector(tp, query, context, fake_ssd_rpc, layer_id=shared)
            == expected
        )
        assert torch.equal(context["fa_block_table"], fa_blocks)
        assert calls - initial_calls == (1 if rank == 0 else 0)

    # Persistent tables from the previous step must never satisfy an S layer.
    context["context_generation"] += 1
    with pytest.raises(RuntimeError, match="current step's selection from F layer 2"):
        run_tp_ssd_selector(tp, query, context, fake_ssd_rpc, layer_id=3)

    _check_token_reuse(tp, context, full_q, prefix, tail)


def _check_token_reuse(
    tp: GroupCoordinator,
    context: dict,
    full_q: torch.Tensor,
    prefix: torch.Tensor,
    tail: torch.Tensor,
) -> None:
    """Only refresh misses and assemble the current pages on every rank."""
    size = tp.world_size
    rank = tp.rank_in_group
    last = size - 1
    query_rows = context["aissd_tp_query_rows"]
    context["active_reqs"] = torch.tensor([size], dtype=torch.int32)
    for name in NATIVE_SELECTOR_ROW_TENSORS:
        context.setdefault(name, torch.zeros(size, dtype=torch.int32))

    rpc_rows = []

    def fake_ssd_rpc(query: torch.Tensor, rpc_context: dict) -> None:
        rows = (rpc_context["aissd_candidate_chunk_ids"][:, 0] // 32).tolist()
        assert int(rpc_context["active_reqs"][0]) == len(rows)
        assert torch.equal(query, current_full_q[list(query_rows)][rows].flatten(1, 2))
        assert rpc_context["req_token_lens"].numel() == len(rows)
        rpc_rows.append(rows)

        start = column * 2
        pages = prefix[rows, start : start + 2]
        rpc_context["aissd_rpc_selected_chunk_ids"][:, 0].copy_(
            rpc_context["aissd_candidate_chunk_ids"][:, column]
        )
        rpc_context["aissd_rpc_selected_chunk_lens"].fill_(1)
        rpc_context["selected_block_table"][:, :2].copy_(pages)
        rpc_context["selected_block_lens"].fill_(2)
        rpc_context["selected_ready_flags"].fill_(1)
        rpc_context["fa_block_table"].copy_(torch.cat((pages, tail[rows]), dim=1))
        rpc_context["fa_block_lens"].fill_(3)
        rpc_context["fa_seq_lens"].copy_(rpc_context["local_token_lens"] + 4)

    expected = [[0] for _ in range(size)]
    current_full_q = full_q.clone()
    for step, misses in enumerate(
        (list(range(size)), [last], [], list(range(last)), [0, last])
    ):
        if step == 1:
            current_full_q[query_rows[last]].neg_()
        # Step 3 expires the original anchors. At step 4 a signature change
        # forces row 0 to refresh and the last row reaches its expiry.
        signatures = ((2 if step == 4 else 1),) + (1,) * last
        context["context_generation"] += 1
        context["aissd_tp_decode_steps"] = (step,) * size
        column = int(step > 0)
        for row in misses:
            expected[row] = [4 * column]

        def select_on_leader(
            query: torch.Tensor, signatures: tuple[int, ...] = signatures
        ):
            return select_tp_tokens(
                query, context, 0, signatures, fake_ssd_rpc, torch.equal, 3
            )

        rpc_rows.clear()
        query = current_full_q[:, rank]
        assert (
            run_tp_ssd_selector(tp, query, context, select_on_leader, layer_id=0)
            == expected
        )
        assert (
            run_tp_ssd_selector(tp, query, context, select_on_leader, layer_id=1)
            == expected
        )
        assert rpc_rows == ([misses] if rank == 0 and misses else [])
        assert int(context["active_reqs"][0]) == size
        for row, starts in enumerate(expected):
            offset = starts[0] // 2
            assert torch.equal(
                context["fa_block_table"][row],
                torch.cat((prefix[row, offset : offset + 2], tail[row])),
            )

    context["context_generation"] += 1
    context["req_ids"].reverse()
    context["aissd_tp_query_rows"] = query_rows[::-1]
    context["aissd_tp_decode_steps"] = (5,) * size
    for name in (*NATIVE_SELECTOR_ROW_TENSORS, "slot_mapping_table"):
        context[name] = context[name].flip(0)
    context["fa_block_table"].zero_()

    def select_after_reordering(query: torch.Tensor):
        return select_tp_tokens(
            query, context, 0, (1,) * last + (2,), fake_ssd_rpc, torch.equal, 3
        )

    rpc_rows.clear()
    assert (
        run_tp_ssd_selector(tp, query, context, select_after_reordering, layer_id=0)
        == expected[::-1]
    )
    assert rpc_rows == []
    assert torch.equal(
        context["fa_block_table"], torch.cat((prefix[:, 2:], tail), dim=1).flip(0)
    )


def test_tp_attention_metadata_preserves_dense_prefill() -> None:
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    dense_table = torch.arange(15, dtype=torch.int32).reshape(3, 5)
    dense_lens = torch.full((3,), 9, dtype=torch.int32)
    dense_meta = FlashAttentionMetadata(
        num_actual_tokens=5,
        max_query_len=3,
        query_start_loc=torch.tensor([0, 1, 4, 5], dtype=torch.int32),
        max_seq_len=9,
        seq_lens=dense_lens,
        block_table=dense_table,
        slot_mapping=torch.arange(5),
        scheduler_metadata=torch.ones(1),
    )
    fa_blocks = torch.tensor([[7, 2, 21], [11, 3, 22]], dtype=torch.int32)
    sparse_lens = torch.tensor([5, 6], dtype=torch.int32)
    context = {
        "aissd_tp_batch_rows": (0, 2),
        "fa_block_table": fa_blocks,
        "fa_seq_lens": sparse_lens,
    }
    sparse_meta = build_tp_attention_metadata(dense_meta, context)
    assert sparse_meta.causal is True
    assert sparse_meta.scheduler_metadata is None
    assert sparse_meta.query_start_loc is dense_meta.query_start_loc
    assert sparse_meta.max_query_len == 3
    assert torch.equal(sparse_meta.block_table[[0, 2], :3], fa_blocks)
    assert torch.equal(sparse_meta.seq_lens[[0, 2]], sparse_lens)
    assert torch.equal(sparse_meta.block_table[1], dense_table[1])
    assert sparse_meta.seq_lens[1] == 9
    assert dense_meta.seq_lens.tolist() == [9, 9, 9]


def test_tp_attention_metadata_all_sparse_decode() -> None:
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    metadata = FlashAttentionMetadata(
        num_actual_tokens=2,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_seq_len=12,
        seq_lens=torch.tensor([11, 12], dtype=torch.int32),
        block_table=torch.arange(12, dtype=torch.int32).reshape(2, 6),
        slot_mapping=torch.arange(2),
    )
    context = {
        "aissd_tp_batch_rows": (0, 1),
        "fa_block_table": torch.tensor([[1, 3, 5], [6, 8, 10]]),
        "fa_seq_lens": torch.tensor([5, 6]),
        "fa_max_seq_len": 6,
    }
    compact = build_tp_attention_metadata(metadata, context)
    assert compact.causal is False
    assert compact.block_table.tolist() == [[1, 3, 5], [6, 8, 10]]
    assert compact.seq_lens.tolist() == [5, 6]
    assert compact.max_seq_len == 6


@pytest.mark.parametrize("tp_size", [2, 4])
def test_ssd_sparse_kv_tp(tp_size: int, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    mp.spawn(
        _run_workers,
        args=(tp_size, f"file://{tmp_path / 'tp_rendezvous'}"),
        nprocs=tp_size,
    )


def _resident_pool_config(tmp_path, *, staged: bool = False):
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        KVTransferConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "num_hidden_layers": 2,
                "max_position_embeddings": 64,
                "vocab_size": 32,
            }
        ),
        encoding="utf-8",
    )
    parallel = ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp")
    return VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            enforce_eager=True,
            dtype="bfloat16",
            skip_tokenizer_init=True,
        ),
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(block_size=2, enable_prefix_caching=False),
        parallel_config=parallel,
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_seqs=4,
            max_num_batched_tokens=8 if staged else 64,
            enable_chunked_prefill=staged,
            async_scheduling=False,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheConnectorV1",
            kv_role="kv_both",
            kv_connector_extra_config={
                "lmcache.aissd_gpu_resident_tokens": 8,
                "lmcache.aissd_gpu_resident_chunk_size": 4,
                "lmcache.sparse_kv_top_n_chunks": 1,
                "lmcache.aissd_gpu_prefill_mode": "staged" if staged else "legacy",
            },
        ),
    )


def _resident_pool(num_blocks: int):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    spec = FullAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
    )
    return KVCacheManager(
        KVCacheConfig(num_blocks, [], [KVCacheGroupSpec(["layer0"], spec)]),
        max_model_len=64,
        scheduler_block_size=2,
        hash_block_size=2,
        enable_caching=False,
    )


def _resident_request(req_id: str):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    return Request(
        request_id=req_id,
        prompt_token_ids=[1] * 16,
        sampling_params=SamplingParams(max_tokens=2),
        pooling_params=None,
    )


def test_tp_resident_pool_recycles_only_the_ready_prefix(tmp_path) -> None:
    manager = _resident_pool(32)
    manager.configure_aissd_residency(_resident_pool_config(tmp_path))
    a, b = [
        _resident_request(req_id)
        for req_id in ("a", "b")
    ]
    for req in (a, b):
        assert manager.allocate_slots(req, 16) is not None
        req.num_computed_tokens = 16
        req.append_output_token_ids(2)
    b_blocks = manager.get_block_ids("b")[0]

    manager.prepare_aissd_residency(b, 1)
    assert manager.aissd_resident_snapshots(["a", "b"]) == {}

    manager.aissd_mark_archive_ready({"a": 16, "b": 16})
    b.num_preemptions = 1
    manager.prepare_aissd_residency(b, 1)
    before = manager.block_pool.get_num_free_blocks()
    manager.prepare_aissd_residency(a, 1)
    assert manager.block_pool.get_num_free_blocks() == before + 6
    assert manager.allocate_slots(a, 1) is not None
    snapshots = manager.aissd_resident_snapshots(["a", "b"])
    assert set(snapshots) == {"a"}
    state = snapshots["a"]
    assert state["owned_blocks"] == 3
    assert state["released_blocks"] == 6
    assert manager.get_block_ids("b")[0] == b_blocks
    manager.free(a)
    assert manager.block_pool.get_num_free_blocks() == 31 - len(b_blocks)
    manager.free(b)
    assert manager.block_pool.get_num_free_blocks() == 31


def test_tp_staged_prefill_hands_off_cold_and_aligned_warm_prefixes(tmp_path) -> None:
    """Recycle confirmed pages while an aligned warm row joins a resident Decode."""
    from vllm.v1.core.aissd_resident_cache import staged_prefill_pool_blocks

    config = _resident_pool_config(tmp_path, staged=True)
    # Four 6-page windows and one shared null page, independent of model length.
    assert staged_prefill_pool_blocks(config) == 25
    manager = _resident_pool(25)
    manager.configure_aissd_residency(config)
    a, b = _resident_request("a"), _resident_request("b")

    assert manager.allocate_slots(a, 6) is not None
    a.num_computed_tokens = 6
    manager.aissd_mark_archive_ready({"a": 4})
    assert manager.allocate_slots(a, 6) is not None
    cold = manager.aissd_resident_snapshots(["a"])["a"]
    assert cold["logical_block_ids"][:2] == [0, 0]
    assert cold["owned_blocks"] == 4
    assert cold["released_blocks"] == 2

    a.num_computed_tokens = 12
    manager.aissd_mark_archive_ready({"a": 12})
    assert manager.allocate_slots(a, 4) is not None
    a.num_computed_tokens = 16
    a.append_output_token_ids(2)
    with pytest.raises(RuntimeError, match="not committed the final prompt prefix"):
        manager.prepare_aissd_residency(a, 1)

    manager.aissd_mark_archive_ready({"a": 16})
    manager.prepare_aissd_residency(a, 1)
    assert manager.allocate_slots(a, 1) is not None
    assert manager.allocate_slots(b, 1, num_external_computed_tokens=15) is not None
    mixed = manager.aissd_resident_snapshots(["a", "b"])
    assert mixed["a"]["bootstrap"] is False
    assert mixed["a"]["logical_block_ids"][:8] == [0] * 8
    assert mixed["a"]["released_blocks"] == 8
    warm = mixed["b"]
    assert warm["prefill"] and warm["prefix_tokens"] == 12
    assert warm["external_tail_tokens"] == 3
    assert warm["logical_block_ids"][:6] == [0] * 6
    assert warm["owned_blocks"] == 2
    assert not set(mixed["a"]["hot_block_ids"]) & set(warm["logical_block_ids"])

    b.num_computed_tokens = 16
    b.append_output_token_ids(2)
    manager.aissd_mark_archive_ready({"b": 16})
    manager.prepare_aissd_residency(b, 1)
    assert manager.allocate_slots(b, 1) is not None
    warm_decode = manager.aissd_resident_snapshots(["b"])["b"]
    assert warm_decode["bootstrap"] is False
    assert warm_decode["logical_block_ids"][:8] == [0] * 8
    manager.free(a)
    manager.free(b)
    assert manager.block_pool.get_num_free_blocks() == 24
