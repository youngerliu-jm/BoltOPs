# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Entry points for TileLang weighted (non-QSA) MQA prefill."""

from __future__ import annotations

import math
from typing import Optional

import torch

from boltops.mqa_logits.tilelang.configs.mqa_prefill import ( 
    resolve_get_config_fp8 as resolve_get_prefill_config_fp8,
    resolve_get_config_weighted as resolve_get_weighted_prefill_config,
)
from boltops.utility.arch_info import get_device_info

from ..common import mqa as _common


def prefill_mask_launch_kwargs(rows: int, keys: int) -> dict[str, int | bool]:
    """Shape heuristic for the prefill invalid-range mask."""
    long_key = keys >= 8 * 1024
    very_long_key = keys >= 64 * 1024
    large_rows = rows >= 4096
    return dict(
        steady_phases=16 if very_long_key else 1,
        row_phases=4 if large_rows and very_long_key else 1,
        reverse_suffix=long_key,
    )


def weighted_mqa_prefill(
    Q: torch.Tensor,
    KV: torch.Tensor,
    kv_scales: Optional[torch.Tensor],
    weights: torch.Tensor,
    cu_starts: torch.Tensor,
    cu_ends: torch.Tensor,
    *, 
    D_out: Optional[torch.Tensor] = None,
    effective_range: Optional[int] = None,
) -> torch.Tensor:
    """Weighted (non-QSA) MQA logits prefill on the 4p+4c+4c WASP schedule.

    ``logits[m, n] = sum_h relu(Q[m, h] . K[n]) * W[m, h]`` for BF16.
    Providing per-Key ``kv_scales`` selects the independent E4M3FN kernel
    and multiplies each Key column by its scale. Both paths output FP32.
    Falls back to the architecture-independent kernel when TileLang or fixed
    WASP geometry does not apply.
    """
    from ..common.mqa_logits import (
        weighted_mqa_prefill as generic_weighted_mqa_prefill,
    )

    if kv_scales is not None:
        return _weighted_mqa_prefill_fp8(
            Q,
            KV,
            kv_scales,
            weights,
            cu_starts,
            cu_ends,
            D_out=D_out,
            effective_range=effective_range,
        )
    if (
        not _common.HAS_TILELANG
        or Q.ndim != 3
        or Q.shape[1] not in (4, 8, 32, 64)
        or Q.shape[-1] != 128
        or KV.ndim != 2
    ):
        return generic_weighted_mqa_prefill(
            Q,
            KV,
            kv_scales,
            weights,
            cu_starts,
            cu_ends,
            D_out=D_out,
        )

    if Q.dtype != torch.bfloat16 or KV.dtype != torch.bfloat16:
        raise ValueError(f"expects bf16 Q/KV, got {Q.dtype}/{KV.dtype}")
    if Q.shape[-1] != KV.shape[-1]:
        raise ValueError(
            f"expects Q [rows, H, D] and KV [keys, D], got {tuple(Q.shape)} "
            f"and {tuple(KV.shape)}"
        )
    rows, heads = Q.shape[0], Q.shape[1]
    keys = KV.shape[0]
    if weights.shape != (rows, heads):
        raise ValueError(
            f"weights must be [rows, H]={rows, heads}, got {tuple(weights.shape)}"
        )

    if D_out is not None:
        if D_out.shape != (rows, keys) or D_out.dtype != torch.float32:
            raise ValueError("D_out must be float32 [rows, keys]")
        logits = D_out
    else:
        logits = torch.empty((rows, keys), dtype=torch.float32, device=Q.device)
    if not rows or not keys:
        return logits.fill_(-float("inf"))

    from .mqa_prefill_wasp_weighted import (
        _tilelang_mqa_prefill_wasp_weighted_kernel,
    )

    device_info = get_device_info(Q.device)
    config = resolve_get_weighted_prefill_config(device_info.arch)(
        rows,
        keys,
        device_info.cu_count,
        effective_range=effective_range,
        num_heads=heads,
    )
    starts = cu_starts.to(device=Q.device, dtype=torch.int32).contiguous()
    ends = cu_ends.to(device=Q.device, dtype=torch.int32).contiguous()

    _tilelang_mqa_prefill_wasp_weighted_kernel(
        block_q=config.block_q,
        block_n=config.block_n,
        heads=config.heads,
        threads=config.threads,
        rows_divisible=config.rows_divisible,
        n_tile_phases=config.n_tile_phases,
        split_n=config.split_n,
        apply_scale=False,
        dual_die=True,
        use_s_barrier=True,
        bypass_l1=True,
    )(
        Q.contiguous().reshape(-1, 128),
        KV.contiguous(),
        weights.to(device=Q.device, dtype=torch.float32).contiguous(),
        logits,
        starts,
        ends,
        1.0,
    )
    _common._tilelang_qsa_mqa_mask_kernel(
        **prefill_mask_launch_kwargs(rows, keys)
    )(logits, starts, ends)
    return logits


def _weighted_mqa_prefill_fp8(
    Q: torch.Tensor,
    KV: torch.Tensor,
    kv_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_starts: torch.Tensor,
    cu_ends: torch.Tensor,
    *, 
    D_out: Optional[torch.Tensor] = None,
    effective_range: Optional[int] = None,
) -> torch.Tensor:
    """Weighted E4M3FN prefill with per-Key scale and FP32 output."""
    if not _common.HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    if Q.ndim != 3 or KV.ndim != 2 or Q.shape[-1] != KV.shape[-1]:
        raise ValueError("expects Q [rows, H, D] and KV [keys, D] with matching D")
    rows, heads, head_dim = Q.shape
    keys = KV.shape[0]
    if heads not in (4, 8, 32, 64) or head_dim != 128:
        raise NotImplementedError(
            "weighted FP8 WASP requires H in {4,8,32,64}, D=128"
        )
    if Q.dtype != torch.float8_e4m3fn or KV.dtype != torch.float8_e4m3fn:
        raise ValueError("kv_scales requires float8_e4m3fn Q/KV")
    if weights.shape != (rows, heads):
        raise ValueError(f"weights must be [rows, H]={rows, heads}")
    if kv_scales.shape != (keys,) or kv_scales.dtype != torch.float32:
        raise ValueError("kv_scales must be float32 [keys]")
    if cu_starts.shape != (rows,) or cu_ends.shape != (rows,):
        raise ValueError("cu_starts and cu_ends must be [rows]")
    if not Q.is_cuda or any(t.device != Q.device for t in (KV, kv_scales)): 
        raise ValueError("FP8 Q/KV and kv_scales must be on the same GPU")
    if D_out is not None:
        if (
            D_out.shape != (rows, keys)
            or D_out.dtype != torch.float32
            or D_out.device != Q.device
            or not D_out.is_contiguous()
        ):
            raise ValueError("D_out must be contiguous float32 [rows, keys] on Q.device")
        logits = D_out
    else:
        logits = torch.empty((rows, keys), dtype=torch.float32, device=Q.device)
    if not rows or not keys:
        return logits.fill_(-float("inf"))

    from boltops.mqa_logits.tilelang.configs.mqa_prefill.gfx946 import (
        mqa_tail_group_width,
        resolve_mqa_tail_plan,
        select_mqa_dual_die_layout,
    )
    from .mqa_prefill_wasp_weighted_fp8 import (
        _tilelang_mqa_prefill_wasp_weighted_fp8_kernel,
    )

    device_info = get_device_info(Q.device)
    config = resolve_get_prefill_config_fp8(device_info.arch)(
        rows,
        keys,
        device_info.cu_count,
        effective_range=effective_range,
        num_heads=heads,
    )
    starts = cu_starts.to(device=Q.device, dtype=torch.int32).contiguous()
    ends = cu_ends.to(device=Q.device, dtype=torch.int32).contiguous()
    kernel_kwargs = {}
    wg_per_cu = 2
    if heads == 32:
        if config.block_q == 8 and config.block_n == 64:
            kernel_kwargs = dict(producer_regs=12, consumer_regs=120)
            wg_per_cu = 2
        elif config.block_q == 4 and config.block_n == 64:
            kernel_kwargs = dict(producer_regs=8, consumer_regs=92)
            wg_per_cu = 2
        elif config.block_q == 2 and config.block_n == 128:
            kernel_kwargs = dict(producer_regs=8, consumer_regs=80)
            wg_per_cu = 3

    dual_die = device_info.cu_count >= 96
    wave_wgs = device_info.cu_count * wg_per_cu
    q_blocks = (rows + config.block_q - 1) // config.block_q
    phase_range = effective_range if effective_range is not None else keys
    n_tiles = (phase_range + config.block_n - 1) // config.block_n
    q_tile_bytes = config.block_q * heads * head_dim
    kv_slice_bytes = max(1, (phase_range // max(1, config.split_n)) * head_dim)
    layout_kind, group_size = select_mqa_dual_die_layout(
        q_blocks,
        config.split_n,
        q_tile_bytes,
        kv_slice_bytes,
        wave_wgs=wave_wgs,
        dual_die=dual_die,
        use_tail_balance=True,
        n_tiles=n_tiles,
    )
    tail_rects, tail_tiles, main_blocks, tail_factor = resolve_mqa_tail_plan(
        q_blocks,
        config.split_n,
        wave_wgs,
        layout_kind=layout_kind,
        group_size=group_size,
        n_tiles=n_tiles,
    )
    tail_group_width = mqa_tail_group_width(tail_rects, tail_tiles, wave_wgs)

    _tilelang_mqa_prefill_wasp_weighted_fp8_kernel(
        heads=heads,
        block_q=config.block_q,
        block_n=config.block_n,
        threads=config.threads,
        rows_divisible=config.rows_divisible,
        n_tile_phases=config.n_tile_phases,
        split_n=config.split_n,
        apply_scale=False,
        dual_die=dual_die,
        use_s_barrier=True,
        bypass_l1=True,
        layout_kind=layout_kind,
        group_size=group_size,
        wave_wgs=wave_wgs,
        main_blocks=main_blocks,
        tail_tiles=tail_tiles,
        tail_factor=tail_factor,
        tail_group_width=tail_group_width,
        tail_rects=tail_rects,
        **kernel_kwargs,
    )(
        Q.contiguous().reshape(-1, head_dim),
        KV.contiguous(),
        kv_scales.contiguous(),
        weights.to(device=Q.device, dtype=torch.float32).contiguous(),
        logits,
        starts,
        ends,
        1.0,
    )
    _common._tilelang_qsa_mqa_mask_kernel(
        **prefill_mask_launch_kwargs(rows, keys)
    )(logits, starts, ends)
    return logits


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
    kv_scales: Optional[torch.Tensor] = None,
    effective_range: Optional[int] = None,
) -> torch.Tensor:
    """QSA MQA prefill via the weighted WASP kernels using uniform weights.

    When ``score_scale`` is positive (default ``sqrt(128)``),
    ``sum_h relu(Q[m, h] . K[n]) / score_scale`` is equivalent to
    ``weighted_mqa_prefill`` with ``weights = 1.0 / score_scale``.
    """
    if (
        not _common.HAS_TILELANG
        or q.ndim != 3
        or q.shape[1] not in (4, 8, 32, 64)
        or q.shape[2] != 128
    ):
        if kv_scales is not None:
            raise NotImplementedError(
                "FP8 QSA prefill WASP requires H in {4,8,32,64}, D=128"
            )
        return _common.qsa_mqa_prefill(
            q, k, row_starts, row_ends, score_scale, None, effective_range
        )

    _common._validate_q(q)
    _common._validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if q.dtype != k.dtype:
        raise ValueError("QSA query and key dtypes must match")

    rows, heads = q.shape[0], q.shape[1]
    keys = k.shape[0]
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )

    scale = score_scale if score_scale is not None else math.sqrt(128)
    if scale <= 0:
        raise ValueError(f"score_scale must be positive, got {scale}")
    inv_scale = 1.0 / scale

    weights = torch.full(
        (rows, heads), inv_scale, dtype=torch.float32, device=q.device
    )
    if kv_scales is None:
        q_in = q.to(torch.bfloat16)
        k_in = k[:, 0].to(torch.bfloat16)
    else:
        q_in = q
        k_in = k[:, 0]

    return weighted_mqa_prefill(
        q_in,
        k_in,
        kv_scales,
        weights,
        row_starts,
        row_ends,
        effective_range=effective_range,
    )


__all__ = [
    "qsa_mqa_prefill",
    "weighted_mqa_prefill",
    "prefill_mask_launch_kwargs",
]
