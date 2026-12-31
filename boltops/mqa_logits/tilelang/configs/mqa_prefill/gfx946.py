# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Dual-die launch policies for weighted (non-QSA) MQA prefill."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

from .common import QSAMQAPrefillConfig


LDS_BUDGET_BYTES = 128 * 1024
DEFAULT_WAVE_WGS = 192
_LOGICAL_M_CHOICES = (32, 64, 128, 256)
_SPLIT_N_CHOICES = (1, 2, 4, 8, 16, 32, 64)
_MAX_CTA_STARTUP_N_TILES = 2


def _ceil_div(lhs: int, rhs: int) -> int:
    return (lhs + rhs - 1) // rhs


def logical_cta_id(raw_block_id: int, grid_size: int, dual_die: bool = True) -> int:
    """Interleave adjacent raw CTAs across two dies.

    Even/odd raw CTAs map to the first/second half of the logical grid so
    each die receives a contiguous, balanced slice for both even and odd
    ``grid_size``.
    """
    if dual_die and grid_size >= 2:
        half_ceil = (grid_size + 1) // 2
        return (raw_block_id % 2) * half_ceil + (raw_block_id // 2)
    return raw_block_id


def mqa_decode_tile_mn(
    tile_id: int,
    q_blocks: int,
    split_n: int,
    layout_kind: str = "row",
    group_size: int = 1,
) -> tuple[int, int]:
    """Decode logical tile id into ``(q_block, split_id)``."""
    if layout_kind == "row":
        return tile_id // split_n, tile_id % split_n
    if layout_kind == "group_m":
        band_tiles = group_size * split_n
        band_m0 = (tile_id // band_tiles) * group_size
        cur_s = min(group_size, q_blocks - band_m0)
        rem = tile_id % band_tiles
        return band_m0 + rem % cur_s, rem // cur_s
    if layout_kind == "group_n":
        band_tiles = q_blocks * group_size
        band_n0 = (tile_id // band_tiles) * group_size
        cur_s = min(group_size, split_n - band_n0)
        rem = tile_id % band_tiles
        return rem // cur_s, band_n0 + rem % cur_s
    raise ValueError(f"unsupported MQA tile layout: {layout_kind}")


def mqa_tail_coarse_rects(
    q_blocks: int,
    split_n: int,
    main_blocks: int,
    layout_kind: str = "row",
    group_size: int = 1,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return <= 3 disjoint coarse rectangles ``(tq0, tq1, tn0, tn1)`` uncovered by main_blocks."""
    total_blocks = q_blocks * split_n
    if main_blocks >= total_blocks:
        return ()
    rects: list[tuple[int, int, int, int]] = []
    if layout_kind == "row":
        r0, c0 = divmod(main_blocks, split_n)
        if c0:
            rects.append((r0, r0 + 1, c0, split_n))
            if r0 + 1 < q_blocks:
                rects.append((r0 + 1, q_blocks, 0, split_n))
        else:
            rects.append((r0, q_blocks, 0, split_n))
    elif layout_kind == "group_m":
        band_tiles = group_size * split_n
        band_m0 = (main_blocks // band_tiles) * group_size
        cur_s = min(group_size, q_blocks - band_m0)
        rem = main_blocks % band_tiles
        if rem:
            col0, row_off = divmod(rem, cur_s)
            if row_off:
                rects.append((band_m0 + row_off, band_m0 + cur_s, col0, col0 + 1))
                col0 += 1
            if col0 < split_n:
                rects.append((band_m0, band_m0 + cur_s, col0, split_n))
            if band_m0 + cur_s < q_blocks:
                rects.append((band_m0 + cur_s, q_blocks, 0, split_n))
        else:
            rects.append((band_m0, q_blocks, 0, split_n))
    elif layout_kind == "group_n":
        band_tiles = q_blocks * group_size
        band_n0 = (main_blocks // band_tiles) * group_size
        cur_s = min(group_size, split_n - band_n0)
        rem = main_blocks % band_tiles
        if rem:
            row0, col_off = divmod(rem, cur_s)
            if col_off:
                rects.append((row0, row0 + 1, band_n0 + col_off, band_n0 + cur_s))
                row0 += 1
            if row0 < q_blocks:
                rects.append((row0, q_blocks, band_n0, band_n0 + cur_s))
            if band_n0 + cur_s < split_n:
                rects.append((0, q_blocks, band_n0 + cur_s, split_n))
        else:
            rects.append((0, q_blocks, band_n0, split_n))
    else:
        raise ValueError(f"unsupported MQA tile layout: {layout_kind}")
    return tuple(rects)


def plan_mqa_tail_rects(
    q_blocks: int,
    split_n: int,
    wave_wgs: int,
    tail_factor: int = 2,
    layout_kind: str = "row",
    group_size: int = 1,
    n_tiles: Optional[int] = None,
    min_k_tiles_per_fine: int = 4,
) -> tuple[tuple[tuple[int, int, int, int, int, int], ...], int, int]:
    """Plan <= 3 fine tail rectangles as ``(tq0, tn0, rq, rn_fine, offset, count)``.

    Each coarse tile ``(tq, tn)`` in the uncovered tail wave is split along K
    by ``tail_factor`` (``eff_split_n = split_n * tail_factor``).
    Returns ``(plan, tail_tiles, main_blocks)``.
    """
    if tail_factor <= 1 or wave_wgs <= 0:
        return (), 0, 0
    total_blocks = q_blocks * split_n
    full_waves, remainder = divmod(total_blocks, wave_wgs)
    if full_waves == 0 or remainder == 0:
        return (), 0, 0
    # Only split small tail waves (< 1/3 of a full wave); larger remainders
    # already occupy most CUs and K-splitting adds redundant startup overhead.
    if remainder * 3 >= wave_wgs:
        return (), 0, 0
    if n_tiles is not None and n_tiles < split_n * tail_factor * min_k_tiles_per_fine:
        return (), 0, 0
    main_blocks = full_waves * wave_wgs
    coarse_rects = mqa_tail_coarse_rects(
        q_blocks, split_n, main_blocks, layout_kind, group_size
    )
    plan: list[tuple[int, int, int, int, int, int]] = []
    offset = 0
    for tq0, tq1, tn0, tn1 in coarse_rects:
        rq = tq1 - tq0
        rn_fine = (tn1 - tn0) * tail_factor
        if rq <= 0 or rn_fine <= 0:
            continue
        count = rq * rn_fine
        plan.append((tq0, tn0 * tail_factor, rq, rn_fine, offset, count))
        offset += count
    if not plan or offset > wave_wgs:
        return (), 0, 0
    return tuple(plan), offset, main_blocks


def resolve_mqa_tail_plan(
    q_blocks: int,
    split_n: int,
    wave_wgs: int,
    layout_kind: str = "row",
    group_size: int = 1,
    n_tiles: Optional[int] = None,
    tail_factor: Optional[int] = None,
    min_k_tiles_per_fine: int = 4,
) -> tuple[tuple[tuple[int, int, int, int, int, int], ...], int, int, int]:
    """Resolve ``(tail_rects, tail_tiles, main_blocks, effective_tail_factor)``."""
    candidates = (tail_factor,) if tail_factor is not None else (4, 2)
    for factor in candidates:
        if factor is None or factor <= 1:
            continue
        rects, count, main_blocks = plan_mqa_tail_rects(
            q_blocks,
            split_n,
            wave_wgs,
            tail_factor=factor,
            layout_kind=layout_kind,
            group_size=group_size,
            n_tiles=n_tiles,
            min_k_tiles_per_fine=min_k_tiles_per_fine,
        )
        if count > 0:
            return rects, count, main_blocks, factor
    return (), 0, 0, 1


def mqa_tail_group_width(
    tail_rects: tuple[tuple[int, int, int, int, int, int], ...],
    tail_tiles: int,
    wave_wgs: int,
) -> int:
    """Choose the KV-grouping width for ``mqa_grouped_tail_id``."""
    if not tail_rects or tail_tiles <= 1:
        return 0
    if len(tail_rects) == 1:
        rn = tail_rects[0][3]
        if rn > 1 and tail_tiles >= 2 * rn and wave_wgs >= 2 * rn:
            return rn
        return 0
    rn0 = tail_rects[0][3]
    if (
        rn0 > 1
        and all(r[3] == rn0 for r in tail_rects)
        and tail_tiles >= 2 * rn0
        and wave_wgs >= 2 * rn0
    ):
        return rn0
    return 0


def mqa_grouped_tail_id(raw_tail_id: int, group_width: int, tail_tiles: int) -> int:
    """Group tail CTA ids for balanced dual-die assignment."""
    if group_width <= 1:
        return raw_tail_id
    group_size = 2 * group_width
    grouped_extent = (tail_tiles // group_size) * group_size
    if not grouped_extent:
        return raw_tail_id
    grouped_id = (
        (raw_tail_id // group_size) * group_size
        + (raw_tail_id % 2) * group_width
        + (raw_tail_id // 2) % group_width
    )
    if grouped_extent == tail_tiles:
        return grouped_id
    return grouped_id if raw_tail_id < grouped_extent else raw_tail_id


def select_mqa_dual_die_layout(
    q_blocks: int,
    split_n: int,
    q_tile_bytes: int,
    kv_slice_bytes: int,
    wave_wgs: int = DEFAULT_WAVE_WGS,
    dual_die: bool = True,
    use_tail_balance: bool = True,
    n_tiles: Optional[int] = None,
) -> tuple[str, int]:
    """Select minimum weighted semi-perimeter tile layout (row / group_m / group_n)."""
    total_blocks = q_blocks * split_n
    if not dual_die or total_blocks <= 1 or q_blocks <= 1 or split_n <= 1:
        return "row", 1
    use_dual = wave_wgs >= 2 and wave_wgs % 2 == 0
    c_die = wave_wgs // 2 if use_dual else wave_wgs
    candidates: list[tuple[str, int]] = [("row", 1)]
    sm = math.sqrt(c_die * max(1, kv_slice_bytes) / max(1, q_tile_bytes))
    sn = math.sqrt(c_die * max(1, q_tile_bytes) / max(1, kv_slice_bytes))
    for s in sorted({max(1, math.floor(sm)), max(1, math.ceil(sm)), 4, 6, 8}):
        if 1 < s <= q_blocks:
            candidates.append(("group_m", s))
    for s in sorted({1, max(1, math.floor(sn)), max(1, math.ceil(sn)), 2, 4, 6, 8}):
        if 1 <= s <= split_n:
            candidates.append(("group_n", s))

    full_waves = total_blocks // wave_wgs
    best = None
    for kind, s in candidates:
        has_balanced_tail = False
        if use_tail_balance and full_waves > 0 and full_waves * wave_wgs < total_blocks:
            _, cand_tail, _, _ = resolve_mqa_tail_plan(
                q_blocks,
                split_n,
                wave_wgs,
                layout_kind=kind,
                group_size=s,
                n_tiles=n_tiles,
            )
            has_balanced_tail = cand_tail > 0
        waves = full_waves if has_balanced_tail else _ceil_div(total_blocks, wave_wgs)
        active_total = full_waves * wave_wgs if has_balanced_tail else total_blocks
        cost = 0
        for wave in range(waves):
            wave_count = min(wave_wgs, active_total - wave * wave_wgs)
            die_tiles: tuple[list[tuple[int, int]], ...] = ([], []) if use_dual else ([],)
            base = wave * wave_wgs
            for raw_id in range(wave_count):
                tid = base + logical_cta_id(raw_id, wave_count, use_dual)
                tq, tn = mqa_decode_tile_mn(tid, q_blocks, split_n, kind, s)
                die_tiles[raw_id % 2 if use_dual else 0].append((tq, tn))
            for tiles in die_tiles:
                if tiles:
                    cost += (
                        len({r for r, _ in tiles}) * q_tile_bytes
                        + len({c for _, c in tiles}) * kv_slice_bytes
                    )
        tail_penalty = (
            0
            if (not use_tail_balance or full_waves == 0 or full_waves * wave_wgs == total_blocks or has_balanced_tail)
            else 1
        )
        key = (tail_penalty, cost, 0 if kind == "row" else 1, s)
        if best is None or key < best[0]:
            best = (key, kind, s)
    return best[1], best[2]


def select_dual_die_layout(
    grid_m: int,
    grid_n: int,
    num_dies: int = 2,
    group_choices: tuple[int, ...] = (4, 8, 16),
) -> tuple[str, int]:
    """Select CTA traversal layout minimizing per-die semi-perimeter cost.

    Returns ``(layout_mode, group_size)`` where ``layout_mode`` is one of
    ``"row"``, ``"group_m"``, or ``"group_n"``.
    """
    if grid_m <= 0 or grid_n <= 0:
        return ("row", 1)
    total = grid_m * grid_n
    if num_dies <= 1 or total < num_dies:
        return ("row", 1)

    def _eval_cost(mode: str, group: int) -> tuple[int, int, int]:
        # Estimate worst-case unique (M-tiles + N-tiles) touched by any die.
        half = _ceil_div(total, num_dies)
        if mode == "row":
            m_span = _ceil_div(half, grid_n)
            n_span = min(grid_n, half)
        elif mode == "group_m":
            tiles_per_col_group = min(grid_m, group) * grid_n
            m_span = min(grid_m, group) * _ceil_div(half, max(1, tiles_per_col_group))
            n_span = min(grid_n, _ceil_div(half, max(1, min(grid_m, group))))
        else:
            tiles_per_row_group = min(grid_n, group) * grid_m
            n_span = min(grid_n, group) * _ceil_div(half, max(1, tiles_per_row_group))
            m_span = min(grid_m, _ceil_div(half, max(1, min(grid_n, group))))
        return (m_span + n_span, abs(m_span - n_span), group)

    candidates: list[tuple[str, int]] = [("row", 1)]
    for g in group_choices:
        if 1 < g < grid_m:
            candidates.append(("group_m", g))
        if 1 < g < grid_n:
            candidates.append(("group_n", g))
    return min(candidates, key=lambda item: _eval_cost(item[0], item[1]))


def compute_lds_bytes(
    block_q: int,
    block_n: int,
    heads: int,
    head_dim: int = 128,
    elem_bytes: int = 2,
    scale_bytes: int = 0,
) -> tuple[int, int, int, bool]:
    """Return ``(q_bytes, k_pingpong_bytes, scale_pingpong_bytes, use_overlay)``."""
    q_bytes = block_q * heads * head_dim * elem_bytes
    k_pingpong_bytes = 2 * block_n * head_dim * elem_bytes
    scale_pingpong_bytes = 2 * block_n * scale_bytes
    use_overlay = (q_bytes + k_pingpong_bytes + scale_pingpong_bytes) > LDS_BUDGET_BYTES
    return q_bytes, k_pingpong_bytes, scale_pingpong_bytes, use_overlay


@lru_cache(maxsize=1024)
def get_config(
    num_rows: int,
    num_keys: int,
    cu_count: int,
    effective_range: Optional[int] = None,
    num_heads: int = 4,
) -> QSAMQAPrefillConfig:
    """Pick 4p+4c+4c WASP launch tiles."""
    if num_rows <= 0:
        raise ValueError(f"MQA prefill requires num_rows > 0, got {num_rows}")
    if num_keys <= 0:
        raise ValueError(f"MQA prefill requires num_keys > 0, got {num_keys}")
    if cu_count <= 0:
        raise ValueError(f"MQA prefill requires cu_count > 0, got {cu_count}")
    if num_heads not in (4, 8, 32, 64):
        raise ValueError(
            f"WASP requires num_heads in (4, 8, 32, 64), got {num_heads}"
        )
    if effective_range is not None and not 0 < effective_range <= num_keys:
        raise ValueError(
            "effective_range must be in (0, num_keys], got "
            f"{effective_range} for num_keys={num_keys}"
        )

    phase_range = effective_range if effective_range is not None else num_keys
    block_q_choices = tuple(
        logical_m // num_heads
        for logical_m in _LOGICAL_M_CHOICES
        if (
            logical_m % num_heads == 0
            and logical_m // num_heads >= 2
            and logical_m // num_heads % 2 == 0
        )
    )
    if not block_q_choices:
        raise ValueError(
            f"no logical-M choice is divisible by num_heads={num_heads}"
        )

    rows_per_cu = _ceil_div(num_rows, cu_count)
    if num_heads == 4:
        block_q = next(
            (
                candidate
                for candidate in block_q_choices
                if candidate >= rows_per_cu
            ),
            block_q_choices[-1],
        )
        if phase_range >= 32 * 1024:
            preferred_block_q = 64
        elif phase_range >= 8 * 1024:
            preferred_block_q = 32
        else:
            preferred_block_q = block_q_choices[0]
        if preferred_block_q > num_rows:
            preferred_block_q = max(
                candidate
                for candidate in block_q_choices
                if candidate <= max(num_rows, block_q_choices[0])
            )
        block_q = max(block_q, preferred_block_q)
    else:
        preferred_logical_m = 128
        if (
            num_heads == 32
            and phase_range <= 2048
            and num_rows < 4 * cu_count
        ):
            preferred_logical_m = 64
        elif num_heads == 32 and (
            _ceil_div(num_rows, 8) >= cu_count or phase_range >= 16 * 1024
        ):
            preferred_logical_m = 256
        elif num_heads == 8 and rows_per_cu > 16:
            preferred_logical_m = 256
        elif num_heads == 64 and (
            num_rows > 2 * cu_count or phase_range >= 32 * 1024
        ):
            preferred_logical_m = 256
        preferred_block_q = preferred_logical_m // num_heads
        block_q = next(
            (
                candidate
                for candidate in block_q_choices
                if candidate >= preferred_block_q
            ),
            block_q_choices[-1],
        )

    if num_heads in (32, 64):
        n_tile_phases = 1
    elif phase_range <= 2048:
        n_tile_phases = 1
    elif phase_range <= 16 * 1024:
        n_tile_phases = 4
    elif phase_range < 32 * 1024:
        n_tile_phases = 8
    elif phase_range < 64 * 1024:
        n_tile_phases = 16
    else:
        n_tile_phases = 32

    q_ctas = _ceil_div(num_rows, block_q)
    n_tiles = _ceil_div(phase_range, 128)
    if num_heads == 4:
        max_split_n = _SPLIT_N_CHOICES[-1]
        if q_ctas < cu_count:
            max_split_n = max(
                split
                for split in _SPLIT_N_CHOICES
                if q_ctas * split <= cu_count
            )
        split_n = min(
            (
                split
                for split in _SPLIT_N_CHOICES
                if split <= n_tiles and split <= max_split_n
            ),
            key=lambda split: (
                _ceil_div(q_ctas * split, cu_count)
                * (_ceil_div(n_tiles, split) + _MAX_CTA_STARTUP_N_TILES)
                * cu_count
                + q_ctas * split,
                split,
            ),
        )
    elif q_ctas < cu_count:
        split_n = max(
            split
            for split in _SPLIT_N_CHOICES
            if split <= n_tiles and q_ctas * split <= cu_count
        )
    elif num_heads == 64 or phase_range < 16 * 1024:
        split_n = 1
    elif num_heads == 8 and phase_range >= 32 * 1024:
        split_n = 4
    else:
        split_n = 2
    n_tile_phases = max(1, n_tile_phases // split_n)

    return QSAMQAPrefillConfig(
        block_q=block_q,
        block_n=128,
        threads=768,
        n_tile_phases=n_tile_phases,
        split_n=split_n,
        rows_divisible=num_rows % block_q == 0,
        heads=num_heads,
    )


@lru_cache(maxsize=1024)
def get_config_weighted(
    num_rows: int,
    num_keys: int,
    cu_count: int,
    effective_range: Optional[int] = None,
    num_heads: int = 4,
) -> QSAMQAPrefillConfig:
    """Weighted (non-QSA) BF16 prefill launch policy."""
    return get_config(
        num_rows,
        num_keys,
        cu_count,
        effective_range=effective_range,
        num_heads=num_heads,
    )


@lru_cache(maxsize=1024)
def get_config_fp8(
    num_rows: int,
    num_keys: int,
    cu_count: int,
    effective_range: Optional[int] = None,
    num_heads: int = 4,
) -> QSAMQAPrefillConfig:
    """Weighted (non-QSA) FP8 E4M3FN prefill launch policy."""
    cfg = get_config(
        num_rows,
        num_keys,
        cu_count,
        effective_range=effective_range,
        num_heads=num_heads,
    )
    if num_heads == 32:
        if num_rows <= 4:
            block_q, block_n, target_wg_per_cu = 2, 128, 3
        elif num_rows <= 32:
            block_q, block_n, target_wg_per_cu = 4, 64, 2
        else:
            block_q, block_n, target_wg_per_cu = 8, 64, 2
        phase_range = effective_range if effective_range is not None else num_keys
        q_ctas = _ceil_div(num_rows, block_q)
        n_tiles = _ceil_div(phase_range, block_n)
        target_wgs = target_wg_per_cu * cu_count
        max_split_by_k = max(1, n_tiles // 4)
        if q_ctas < target_wgs:
            # Allow arbitrary positive split_n (including non-power-of-two)
            # so that q_ctas * split_n fills target_wgs cleanly with minimal tail.
            split_n = min(_ceil_div(target_wgs, q_ctas), max_split_by_k, 64)
            split_n = max(1, split_n)
        else:
            split_n = 1
        return QSAMQAPrefillConfig(
            block_q=block_q,
            block_n=block_n,
            threads=cfg.threads,
            n_tile_phases=1,
            split_n=split_n,
            rows_divisible=num_rows % block_q == 0,
            heads=num_heads,
        )
    return cfg


__all__ = [
    "LDS_BUDGET_BYTES",
    "DEFAULT_WAVE_WGS",
    "QSAMQAPrefillConfig",
    "compute_lds_bytes",
    "logical_cta_id",
    "mqa_decode_tile_mn",
    "mqa_tail_coarse_rects",
    "plan_mqa_tail_rects",
    "resolve_mqa_tail_plan",
    "mqa_tail_group_width",
    "mqa_grouped_tail_id",
    "select_mqa_dual_die_layout",
    "select_dual_die_layout",
    "get_config",
    "get_config_weighted",
    "get_config_fp8",
]
