# SPDX-License-Identifier: Apache-2.0
"""Passive L4 observer for actual SSD sparse FA decode rows. Never drives inference."""

import json
import math
import os
from contextvars import ContextVar
from functools import lru_cache

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def as_list(t):
    return [int(x) for x in t.detach().cpu().tolist()]


def layout(ctx, meta, cache, layer, row=0):
    """Derive logical chunk numbers independently of the compact FA table."""
    check(not ctx.get("aissd_resident_active"), "resident mode is unsupported")
    check(0 <= row < int(ctx["host_active_reqs"]), "inactive row")
    check(not ctx.get("aissd_selector_reused"), "reused selection")
    check(ctx.get("aissd_selector_backend") in ("ssd-cpu", "ssd-npu"),
          "expected SSD selector")
    check(len(cache.shape) == 5 and cache.shape[1] == 2, "expected [B,2,N,H,D]")
    check(str(cache.dtype) == "torch.bfloat16", "requires BF16 KV")
    block = int(cache.shape[2])
    chunk = int(ctx["chunk_size"])
    check(chunk > 0 and block > 0 and chunk % block == 0, "unaligned chunk size")
    check(block == int(ctx["block_size"]), "KV page size mismatch")
    n = int(meta.seq_lens[row].item())
    hit = int(ctx["req_vllm_cached_tokens"][row].item())
    end = int(ctx["req_lmcache_cached_tokens"][row].item())
    left = int(ctx["host_apc_prefix_tokens"][row])
    check(0 <= left <= hit <= end < n and end % chunk == 0,
          f"unsupported cache boundaries {left} {hit} {end} {n}")
    check(left == hit // chunk * chunk, "APC boundary not aligned down")
    check(int(ctx.get("aissd_candidate_active_layer_id", layer)) == layer,
          "candidate metadata is for another layer")
    pages = (n + block - 1) // block
    ordered = meta.block_table[row, :pages]
    dense = as_list(ordered)
    check(len(dense) == len(set(dense)) == pages and min(dense) >= 0
          and max(dense) < cache.shape[0], "missing/duplicate/out-of-range dense pages")
    count = int(ctx["aissd_candidate_count"][row].item())
    ids, starts, ends = [
        as_list(ctx["aissd_candidate_" + key][row, :count])
        for key in ("chunk_ids", "token_start", "token_end")
    ]
    check(len(set(ids)) == len(ids) == len(starts) == len(ends) == count,
          "bad candidate id table")
    check(sorted(starts) == list(range(left, end, chunk))
          and all(b == a + chunk for a, b in zip(starts, ends)),
          "candidate intervals do not exactly partition the expected prefix")
    positions = dict(zip(ids, starts))
    k = int(ctx["aissd_rpc_selected_chunk_lens"][row].item())
    chosen = as_list(ctx["aissd_rpc_selected_chunk_ids"][row, :k])
    check(len(set(chosen)) == len(chosen) == k == min(count, int(ctx["top_n_chunks"]))
          and k > 0 and set(chosen) <= positions.keys(),
          "bad selection count/duplicates/ids")
    selected = [positions[i] // chunk for i in chosen]
    logical = [p for c in selected for p in range(c * (chunk // block),
                                                  (c + 1) * (chunk // block))]
    logical += list(range(left // block)) + list(range(end // block, pages))
    wanted = [dense[j] for j in logical]
    used = int(ctx["fa_block_lens"][row].item())
    actual = as_list(ctx["fa_block_table"][row, :used])
    local = int(ctx["local_token_lens"][row].item())
    fa_len = int(ctx["fa_seq_lens"][row].item())
    record = dict(n=n, block=block, chunk=chunk, hit=hit, aligned=left, lm=end,
                  candidates=count, k=k,
                  selected=selected, fa_len=fa_len, local=local, pages=used,
                  expected_pages=len(wanted), expected_local=left + n - end,
                  expected_fa_len=k * chunk + left + n - end,
                  page_order_ok=(wanted == actual and used == len(wanted)),
                  page_set_ok=(sorted(wanted) == sorted(actual)
                               and used == len(wanted)),
                  length_ok=(local == left + n - end
                             and fa_len == k * chunk + left + n - end))
    if not (record["page_order_ok"] and record["length_ok"]):
        record["first_page_diff"] = next(
            (i for i, pair in enumerate(zip(wanted, actual)) if pair[0] != pair[1]),
            min(len(wanted), len(actual)) if len(actual) != len(wanted) else None)
    return record, ordered


def chunk_stats(q, key, value, scale, chunk):
    """One KV head. Compute a stable log partition and a V mean per Q head/chunk."""
    n, d = key.shape
    width = (n + chunk - 1) // chunk
    logits = np.full((q.shape[0], width * chunk), -np.inf, dtype=np.float32)
    logits[:, :n] = np.einsum("hd,td->ht", q, key, optimize=False) * np.float32(scale)
    logits = logits.reshape(len(q), width, chunk)
    m = logits.max(axis=-1)
    logits -= m[:, :, None]
    np.exp(logits, out=logits)
    sums = logits.sum(axis=-1)
    vs = np.zeros((width * chunk, d), dtype=np.float32)
    vs[:n] = value
    means = np.einsum(
        "hct,ctd->hcd", logits, vs.reshape(width, chunk, d), optimize=False
    )
    means /= sums[:, :, None]
    return np.log(sums) + m, means


def softmax(z):
    exp = np.exp(z - z.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def mix(z, means, keep):
    return np.einsum("hc,hcd->hd", softmax(z[:, keep]), means[:, keep], optimize=False)


def ratio(x, ref):
    return float(np.linalg.norm(x - ref) / max(float(np.linalg.norm(ref)), 1e-12))


def metrics(z, means, out, first, stop, selected):
    """Compare three K-chunk choices using the same Q/K/V and mandatory local KV."""
    remote = np.arange(first, stop)
    all_ids = np.arange(z.shape[1])
    local = all_ids[(all_ids < first) | (all_ids >= stop)]
    k = len(selected)
    check(0 <= first < stop <= z.shape[1] and 0 < k <= len(remote),
          "invalid remote range or budget")
    check(len(set(selected)) == k and all(first <= i < stop for i in selected),
          "selection outside candidate pool")

    # z[h,c] is logsumexp over valid tokens of chunk c. Normalize per head
    # BEFORE averaging. A single scalar rescaling of full mass is not equivalent.
    log_z = z.astype(np.float64, copy=False)
    dense_prob = softmax(log_z)
    mass = dense_prob.mean(axis=0)
    conditional = softmax(log_z[:, remote]).mean(axis=0)
    pool = remote[np.argsort(-conditional, kind="stable")[:k]]
    oracle = remote[np.argsort(-mass[remote], kind="stable")[:k]]
    chosen = np.asarray(selected, dtype=int)
    real_ids = np.r_[chosen, local]
    pool_ids = np.r_[pool, local]
    oracle_ids = np.r_[oracle, local]

    full = mix(z, means, all_ids)
    # Use one reduction order for equivalent sets. Preserve the original
    # Selector order separately in the page audit and the recorded IDs.
    ref = mix(z, means, np.sort(real_ids))
    pool_ref = mix(z, means, np.sort(pool_ids))
    alt = mix(z, means, np.sort(oracle_ids))
    return dict(
        actual_full_rel=ratio(out, full), full_norm=float(np.linalg.norm(full)),
        selected_norm=float(np.linalg.norm(ref)),
        fa_rel=ratio(out, ref), subset_rel=ratio(ref, full),
        oracle_rel=ratio(alt, full),
        fa_max_abs=float(np.abs(out - ref).max()),
        subset_max_abs=float(np.abs(ref - full).max()),
        kept_mass=float(mass[real_ids].sum()),
        oracle_mass=float(mass[oracle_ids].sum()),
        local_mass=float(mass[local].sum()), oracle=[int(x) for x in oracle],
        pool_oracle=pool.tolist(),
        pool_oracle_mass=float(mass[pool_ids].sum()),
        pool_oracle_rel=ratio(pool_ref, full),
        pool_cond_selected=float(conditional[chosen - first].sum()),
        pool_cond_best=float(conditional[pool - first].sum()),
        pool_cond_full_topk=float(conditional[oracle - first].sum()),
        local_mass_head_std=float(dense_prob[:, local].sum(axis=1).std()),
    )


def numerical(cache, ordered, query, actual, rec, scale):
    """Stream one KV head at a time. Never write to any vLLM/LMCache tensors."""
    n = rec["n"]
    _, _, _, hkv, dim = cache.shape
    check(query.shape[0] == actual.shape[0] == 1,
          "expected a single query per decode row")
    chunk = rec["chunk"]
    check(hkv > 0 and dim > 0 and math.isfinite(scale) and scale > 0,
          "invalid shape/scale")
    q = query[0].detach().float().cpu().numpy().reshape(-1, dim)
    out = actual[0].detach().float().cpu().numpy().reshape(-1, dim)
    check(q.shape == out.shape and len(q) % hkv == 0, "unexpected GQA grouping")
    groups = len(q) // hkv
    idx = ordered.detach().to(cache.device).long()
    zs, values = [], []
    for head in range(hkv):
        rows = cache.detach().select(3, head).index_select(0, idx).cpu().float().numpy()
        k = rows[:, 0].reshape(-1, dim)[:n]
        v = rows[:, 1].reshape(-1, dim)[:n]
        z, mean = chunk_stats(q[head * groups:(head + 1) * groups], k, v, scale, chunk)
        zs.append(z)
        values.append(mean)
        del rows, k, v
    return metrics(np.concatenate(zs), np.concatenate(values), out,
                   rec["aligned"] // chunk, rec["lm"] // chunk, rec["selected"])


# Scheduler and attention are observed independently. Never derive the expected
# decode position from the connector's token tracker or reconstructed FA length.
_CURRENT = ContextVar("aissd_attention_output", default=None)
_SAMPLED = set()


def emit(logger, kind, **data):
    text = json.dumps(dict(v=3, kind=kind, **data), allow_nan=False,
                      ensure_ascii=True, separators=(",", ":"))
    logger.info("[aissd-attn-output] %s", text)


@lru_cache(maxsize=1)
def options(depth):
    size = int(os.environ.get("AISSD_ATTN_PROBE_MAX_REQUESTS", "1"))
    steps = int(os.environ.get("AISSD_ATTN_PROBE_MAX_DECODE_TOKENS", "3"))
    start = int(os.environ.get("AISSD_ATTN_PROBE_START_DECODE_STEP", "0"))
    raw = os.environ.get("AISSD_ATTN_PROBE_LAYERS", "all").strip().lower()
    layers = (list(range(depth)) if raw == "all"
              else sorted(set(map(int, raw.split(",")))))
    check(layers and min(layers) >= 0 and max(layers) < depth,
          "invalid probe layer set")
    check(size > 0 and steps > 0, "probe limits must be positive")
    check(start >= 0, "start step must be nonnegative")
    return size, start, steps, layers


def begin(logger, runner, batch):
    depth = int(runner.model_config.hf_text_config.num_hidden_layers)
    size, start, steps, layers = options(depth)
    ids = list(batch.req_ids)
    widths = batch.num_scheduled_tokens[: len(ids)]
    plans = {}
    for i, r in enumerate(ids):
        # Request-state slots and model rows use different indices in V1.
        slot = int(batch.idx_mapping_np[i])
        prompt = int(runner.req_states.prompt_len.np[slot])
        pos = int(batch.num_computed_tokens_np[i])
        step = pos - prompt
        if step < start or step >= start + steps:
            continue
        req = str(r)
        plans[req] = dict(req=req, row=i, prompt=prompt, step=step, n=pos + 1)
    if not plans:
        return _CURRENT.set(None)

    unsupported = None
    cfg = runner.vllm_config
    pc = cfg.parallel_config
    extra = getattr(cfg.kv_transfer_config, "kv_connector_extra_config", None) or {}
    if pc.tensor_parallel_size != 1 or pc.pipeline_parallel_size != 1:
        unsupported = "requires_TP1_PP1"
    elif runner.speculative_config is not None or any(w != 1 for w in widths):
        unsupported = "speculative_or_mixed_query_width"
    elif (int(extra.get("lmcache.aissd_gpu_resident_tokens", 0)) != 0
          or os.getenv("AISSD_SPARSE_KV_PREFILL_POLICY", "").lower() != "full_load"):
        unsupported = "requires_full_KV"
    elif str(extra.get("lmcache.aissd_gpu_coarse_mode", "off")).lower() != "off":
        unsupported = "requires_unfiltered_candidates"
    elif (os.environ.get("AISSD_SPARSE_KV_LAYER_REUSE", "1") != "0"
          or os.environ.get("AISSD_TOKEN_REUSE_STRATEGY", "none").lower() != "none"):
        unsupported = "reuse_not_supported"
    elif os.environ.get("VLLM_KV_CACHE_LAYOUT", "LBNHC").upper() != "LBNHC":
        unsupported = "requires_LBNHC"
    # Snapshot after the connector's start_load_kv, before model.forward.
    from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
        get_sparse_kv_connector,
    )

    conn = get_sparse_kv_connector()
    ctx = conn.get_sparse_kv_step_context(create_if_missing=False) if conn else None
    ctx = ctx or {}
    active = int(ctx.get("host_active_reqs", 0))
    sparse_ids = list(map(str, ctx.get("req_ids", ())))[:active]
    batch_ids = list(map(str, ids))
    sampled = []
    for req, plan in plans.items():
        if req not in sparse_ids:
            status = "no_sparse_context"
        elif unsupported:
            status = unsupported
        elif sparse_ids != batch_ids or len(batch_ids) != active:
            status = "row_mapping_mismatch"
        elif req not in _SAMPLED and len(_SAMPLED) >= size:
            status = "request_limit"
        else:
            _SAMPLED.add(req)
            status = "sample"
            sampled.append(plan)
        emit(logger, "plan", **plan, status=status, layers=layers, depth=depth,
             limit=size, start=start, steps=steps,
             top_n=int(ctx.get("top_n_chunks") or 0),
             host_algo=os.environ.get("AISSD_SPARSE_KV_SELECTOR_ALGO", ""),
             apc=getattr(cfg.cache_config, "enable_prefix_caching", None),
             kv_layout=os.environ.get("VLLM_KV_CACHE_LAYOUT", "LBNHC"),
             ready=bool(ctx.get("host_sparse_decode_ready")))
    return _CURRENT.set((batch_ids, sampled, layers) if sampled else None)


def finish(token):
    _CURRENT.reset(token)


def observe(logger, ctx, layer, meta, query, cache, result, scale, impl):
    state = _CURRENT.get()
    if state is None:
        return
    ids, sampled, layers = state
    layer = int(layer)
    if layer not in layers:
        return
    for plan in sampled:
        row = plan["row"]
        rec = dict(plan, layer=layer)
        try:
            check(int(ctx["host_active_reqs"]) == len(ids)
                  and list(map(str, ctx["req_ids"])) == ids, "row mapping changed")
            check(ctx.get("dense_fallback_safe"), "full KV not confirmed by connector")
            check(impl.sliding_window in (None, -1) and not impl.logits_soft_cap
                  and getattr(impl._fallback_impl, "alibi_slopes", None) is None
                  and getattr(impl._fallback_impl, "sinks", None) is None,
                  "unsupported attention bias, window or soft cap")
            check(getattr(meta, "rswa_window", None) is None
                  and getattr(meta, "mm_prefix_query_range_tensor", None) is None,
                  "unsupported attention mask")
            # 0.34 exposes [blocks, KV heads, tokens, K|V] even for LBNHC.
            # Use a view, never materialize another full KV layer.
            check(len(cache.shape) == 4 and cache.shape[1] == impl.num_kv_heads
                  and cache.shape[3] == 2 * impl.head_size,
                  "unexpected packed KV shape")
            planes = cache.unflatten(-1, (2, impl.head_size)).permute(0, 3, 2, 1, 4)
            bounds = [row, row + 1]
            check(as_list(meta.query_start_loc[row : row + 2]) == bounds
                  and as_list(ctx["fa_query_start_loc"][row : row + 2]) == bounds,
                  "query row mapping mismatch")
            details, ordered = layout(ctx, meta, planes, layer, row)
            rec.update(details)
            check(rec["n"] == plan["n"], "native and scheduled lengths disagree")
            if not all(rec[k] for k in ("page_order_ok", "page_set_ok", "length_ok")):
                rec["error"] = "layout_mismatch"
            else:
                scores = numerical(planes, ordered, query[row : row + 1],
                                   result[row : row + 1], rec, scale)
                check(all(math.isfinite(x) for x in scores.values()
                          if isinstance(x, float)),
                      "nonfinite attention metric")
                rec.update(scores)
        except Exception as exc:
            rec["error"] = type(exc).__name__ + " " + str(exc)[:300]
        emit(logger, "row", **rec)
