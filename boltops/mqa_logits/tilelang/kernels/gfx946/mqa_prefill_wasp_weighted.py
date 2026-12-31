# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.
# Upstream reference: https://github.com/yht183/sglang-das/blob/4cc62ab1d0c7a63c770e2a275d42b67ae20c345c/python/sglang/srt/layers/attention/qsa/mqa.py
"""4p+4c+4c WASP kernel for weighted (non-QSA) MQA logits prefill.

Derived from ``mqa_prefill_wasp.py`` (BF16 QSA WASP), which owns the
12-wave producer/consumer schedule and the 64-KiB LDS arena.  The head
reduction is weighted per (query, head)::

    logits[m, n] = sum_h relu(Q[m, h] . K[n]) * W[m, h]

``W`` is ``[rows, heads]`` float32 and may be negative, so it cannot be
folded into the ReLU.  ``W`` is invariant across the key loop and is **not**
routed through LDS: the WASP arena is already exactly 65536 B, so each
consumer loads its own ``[consumer_q, heads]`` slice global->VGPR once,
before the first producer barrier.
"""

import tilelang
from tilelang import language as T


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_ENABLE_HCU_WDRA: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        # Dynamic cyclic N-tile mapping is bijective, but the symbolic
        # parallel-loop checker cannot prove that after the wrap select
        # and reports false Logits write races for impossible n_tiles
        # combinations.
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: [
            "-ffast-math",
            "-mllvm=-disallow-uniform-vmed3-combine=true",
            "-mllvm=-turn-off-wdra-trap-handler=true",
        ],
    }
)
def _tilelang_mqa_prefill_wasp_weighted_kernel(
    heads: int = 4,
    head_dim: int = 128,
    block_n: int = 64,
    block_q: int = 32,
    num_stages: int = 0,
    threads: int = 768,
    rows_divisible: bool = False,
    n_tile_phases: int = 1,
    split_n: int = 1,
    apply_scale: bool = True,
    dual_die: bool = True,
    producer_regs: int = 16,
    consumer_regs: int = 244,
    use_s_barrier: bool = True,
    bypass_l1: bool = True,
):
    """12-wave (4p+4c+4c) weighted MQA logits prefill."""
    assert heads in (4, 8, 32, 64), "unsupported WASP query-head count"
    assert head_dim == 128, "the WASP schedule fixes head_dim=128"
    assert block_q >= 2 and block_q % 2 == 0
    assert block_q * heads in (32, 64, 128, 256), (
        "WASP requires logical-M=block_q*heads in {32,64,128,256}"
    )
    assert block_n in (32, 64, 128), "the ping-pong design supports block_n=32/64/128"
    assert num_stages == 0, "the kernel owns the software pipeline"
    assert threads == 768, "the WASP schedule requires twelve waves"
    assert n_tile_phases in (1, 2, 4, 8, 16, 32)
    assert split_n in (1, 2, 4, 8, 16, 32, 64)
    consumer_split = 512
    consumer_q = block_q // 2
    consumer_cols = consumer_q * heads
    # At block_q=2, consumer_q is one.  A 2-D/Square wave partition would
    # try to split that singleton Q axis and produces an invalid mapping.
    # FullRow keeps every consumer wave on the Q row and partitions block-N.
    gemm_policy = T.GemmWarpPolicy.FullRow if block_q == 2 else T.GemmWarpPolicy.Square
    # Splitting N=128 shortens the accumulator live range, but the extra
    # GEMM/VALU/store boundary is head-layout sensitive. Preserve the H4/H32
    # schedule and include H8/H64: weighted BF16 R4096 measurements eliminate
    # spill and reduce latency by about 5.3%/7.9%, respectively.
    split_n128_compute = block_q * heads == 256 and heads in (4, 8, 32, 64) and block_n == 128
    score_rows = 64 if split_n128_compute else block_n
    q_lds_bytes = block_q * heads * head_dim * 2
    k_pingpong_lds_bytes = 2 * block_n * head_dim * 2
    lds_budget_bytes = 131072
    use_lds_overlay = q_lds_bytes + k_pingpong_lds_bytes > lds_budget_bytes
    assert max(q_lds_bytes, k_pingpong_lds_bytes) <= lds_budget_bytes, (
        "Q/K ping-pong live ranges cannot fit in the 128-KiB per-Die LDS budget"
    )

    rows = T.dynamic("rows")
    keys = T.dynamic("keys")

    # Each K staging slot owns an independent FREE/READY barrier pair.
    # READY is completed by the producer. FREE is completed after a staged
    # tile has been read by all consumers.
    Q_READY_ABAR = 0
    K_PING_FREE_ABAR = 1
    K_PING_READY_ABAR = 2
    K_PONG_FREE_ABAR = 3
    K_PONG_READY_ABAR = 4

    @T.macro
    def score_gemm(k_local, q_local, scores):
        T.gemm(
            k_local,
            q_local,
            scores,
            transpose_B=True,
            clear_accum=True,
            # Square uses a 2x2 split for block_q>2.  block_q=2 uses FullRow
            # as selected above so all four waves split block-N only.
            policy=gemm_policy,
        )

    @T.macro
    def priority_3():
        T.call_extern("tl::set_prio<3>", dtype="void")

    @T.macro
    def priority_2():
        T.call_extern("tl::set_prio<2>", dtype="void")

    @T.macro
    def priority_1():
        T.call_extern("tl::set_prio<1>", dtype="void")

    @T.macro
    def priority_0():
        T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def wait_k_free(barrier, phase):
        if bypass_l1:
            T.call_extern("tl::abarrier_wait_poll", barrier, phase, dtype="void")

    @T.macro
    def release_initial_k_slots():
        # The initial FREE phase is released by every consumer wave before
        # the producer attempts its first ping/pong load.
        if bypass_l1:
            T.abarrier_arrive(K_PING_FREE_ABAR)
            T.abarrier_arrive(K_PONG_FREE_ABAR)

    @T.macro
    def read_k_ping(shared, local):
        T.ds_read_format(shared, local)
        if bypass_l1:
            T.abarrier_arrive(K_PING_FREE_ABAR)

    @T.macro
    def read_k_pong(shared, local):
        T.ds_read_format(shared, local)
        if bypass_l1:
            T.abarrier_arrive(K_PONG_FREE_ABAR)

    @T.macro
    def read_k_ping_split(shared, local_lo, local_hi):
        T.ds_read_format(shared[0:64, :], local_lo)
        T.ds_read_format(shared[64:128, :], local_hi)
        if bypass_l1:
            T.abarrier_arrive(K_PING_FREE_ABAR)

    @T.macro
    def read_k_pong_split(shared, local_lo, local_hi):
        T.ds_read_format(shared[0:64, :], local_lo)
        T.ds_read_format(shared[64:128, :], local_hi)
        if bypass_l1:
            T.abarrier_arrive(K_PONG_FREE_ABAR)

    @T.macro
    def load_weights(Weights, weights, row_base, query_offset):
        """One global->VGPR load of this consumer's key-invariant weights.

        Issued before the first producer barrier so the latency hides under
        the producer's Q ``matrix_load`` and the cold K ping(0) miss.  The
        consumer waves only ever wait on ``lgkmcnt``, so an in-flight
        ``vmcnt`` load costs nothing across the whole prologue.
        """
        for qi, head in T.Parallel(consumer_q, heads):
            if rows_divisible:
                weights[qi, head] = Weights[row_base + query_offset + qi, head]
            else:
                if row_base + query_offset + qi < rows:
                    weights[qi, head] = Weights[
                        row_base + query_offset + qi, head
                    ]
                else:
                    # Tail rows: score_store suppresses their writes and the
                    # range mask kernel overwrites them with -inf, so any
                    # finite weight works.  Zero keeps the reduction tame.
                    weights[qi, head] = T.float32(0)

    @T.macro
    def score_valu(scores_3d, reduced, weights):
        # W may be negative, so it cannot be folded into the ReLU.  The
        # multiply rides the existing VALU window; weights stay in VGPRs
        # for every n-tile after the prologue load.
        for n, qi, head in T.Parallel(score_rows, consumer_q, heads):
            scores_3d[n, qi, head] = (
                T.max(scores_3d[n, qi, head], 0.0) * weights[qi, head]
            )
        T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)

    def score_for_store(value, inv_scale):
        if not apply_scale:
            return value
        return value * inv_scale

    def tile_row(tile_start, tile_idx, wrap_end, wrap_span):
        row = tile_start + tile_idx * block_n
        if n_tile_phases > 1:
            # The phase is strictly smaller than n_tiles.  The traversal
            # can therefore cross the padded range end at most once, so a
            # branchless select replaces dynamic integer remainder.
            row = T.if_then_else(row >= wrap_end, row - wrap_span, row)
        return row

    @T.macro
    def score_store(
        reduced,
        inv_scale,
        logits,
        row_base,
        query_offset,
        tile_context,
        tile_idx,
        n_offset=0,
    ):
        if rows_divisible:
            for qi, n in T.Parallel(consumer_q, score_rows):
                column = (
                    tile_row(
                        tile_context[0], tile_idx, tile_context[1], tile_context[2]
                    )
                    + n_offset
                    + n
                )
                logits[row_base + query_offset + qi, column] = score_for_store(
                    reduced[n, qi], inv_scale
                )
        else:
            for qi, n in T.Parallel(consumer_q, score_rows):
                column = (
                    tile_row(
                        tile_context[0],
                        tile_idx,
                        tile_context[1],
                        tile_context[2],
                    )
                    + n_offset
                    + n
                )
                if row_base + query_offset + qi < rows:
                    logits[row_base + query_offset + qi, column] = score_for_store(
                        reduced[n, qi], inv_scale
                    )

    @T.macro
    def score_store_boundary(
        reduced,
        inv_scale,
        logits,
        row_base,
        query_offset,
        tile_context,
        end_max,
        tile_idx,
        n_offset=0,
    ):
        if rows_divisible:
            for qi, n in T.Parallel(consumer_q, score_rows):
                column = tile_context[3] + n_offset + n
                if column < end_max:
                    logits[row_base + query_offset + qi, column] = score_for_store(
                        reduced[n, qi], inv_scale
                    )
        else:
            for qi, n in T.Parallel(consumer_q, score_rows):
                column = tile_context[3] + n_offset + n
                if row_base + query_offset + qi < rows and column < end_max:
                    logits[row_base + query_offset + qi, column] = score_for_store(
                        reduced[n, qi], inv_scale
                    )

    @T.macro
    def consumer0(
        q_shared,
        k_ping_shared,
        k_pong_shared,
        q_local,
        k_ping_local,
        k_pong_local,
        scores,
        scores_3d,
        reduced,
        Weights,
        weights,
        logits,
        inv_scale,
        row_base,
        start_min,
        end_max,
        n_tiles,
        full_pairs,
    ):
        # Consumer A owns the first four waves of the logical
        # eight-wave FullCol layout.  Keep every load/read in this
        # explicit tx branch so TileLang sees the intended scope.
        if n_tiles > 0:
            release_initial_k_slots()
            # Issue before the first barrier: nothing below waits on vmcnt.
            load_weights(Weights, weights, row_base, 0)
            T.sync_warp()
            T.ds_read_format(q_shared[0:consumer_cols, :], q_local)
            T.s_waitcnt(0, flag="lgkmcnt")
            T.sync_warp()  # S_init
            if use_lds_overlay:
                T.sync_warp()  # wait until overlaid K ping is ready
            read_k_ping(k_ping_shared, k_ping_local)
            T.s_waitcnt(0, flag="lgkmcnt")
            # Weights are live from here on.  No global store has been
            # issued yet, so vmcnt(0) waits only for load_weights.
            T.s_waitcnt(0)

            if full_pairs > 0:
                T.sync_warp()  # S_ping(0)

                if full_pairs > 1:
                    for pair in T.Serial(full_pairs - 1, annotations={"tl.hcu_loop_unroll_disable": True} if use_s_barrier else None):
                        # Diagonal 1: A read at P3 overlaps B GEMM.
                        priority_1()
                        read_k_pong(k_pong_shared, k_pong_local)
                        T.sched_barrier()
                        # Keep the second diagonal at P3 as well:
                        # LDS issue throughput drops sharply at P2.
                        score_gemm(k_ping_local, q_local, scores)
                        priority_0()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            0,
                            start_min,
                            2 * pair,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_pong(pair)

                        priority_1()
                        read_k_ping(k_ping_shared, k_ping_local)
                        T.sched_barrier()
                        score_gemm(k_pong_local, q_local, scores)
                        priority_0()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            0,
                            start_min,
                            2 * pair + 1,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_ping(pair+1)

                final_ping = 2 * (full_pairs - 1)
                final_pong = final_ping + 1
                priority_1()
                read_k_pong(k_pong_shared, k_pong_local)
                T.sched_barrier()
                score_gemm(k_ping_local, q_local, scores)
                priority_0()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                score_store(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    0,
                    start_min,
                    final_ping,
                )
                T.sched_barrier()
                T.s_waitcnt(0, flag="lgkmcnt")
                T.sync_warp()  # S_pong(final)

                if n_tiles % 2 != 0:
                    tail = 2 * full_pairs
                    priority_1()
                    read_k_ping(k_ping_shared, k_ping_local)
                    T.sched_barrier()
                    score_gemm(k_pong_local, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        final_pong,
                    )
                    T.sched_barrier()
                    T.s_waitcnt(0, flag="lgkmcnt")
                    T.sync_warp()  # S_tail

                    priority_1()
                    score_gemm(k_ping_local, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        end_max,
                        tail,
                    )
                else:
                    priority_1()
                    score_gemm(k_pong_local, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        end_max,
                        final_pong,
                    )
            else:
                # n_tiles == 1
                T.sync_warp()  # S_tail
                priority_1()
                score_gemm(k_ping_local, q_local, scores)
                priority_0()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                score_store_boundary(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    0,
                    start_min,
                    end_max,
                    0,
                )

    @T.macro
    def consumer1(
        q_shared,
        k_ping_shared,
        k_pong_shared,
        q_local,
        k_ping_local,
        k_pong_local,
        scores,
        scores_3d,
        reduced,
        Weights,
        weights,
        logits,
        inv_scale,
        row_base,
        start_min,
        end_max,
        n_tiles,
        full_pairs,
    ):
        # Consumer B owns the second four-wave FullCol slice and
        # stays one main-compute phase ahead of consumer A.
        if n_tiles > 0:
            release_initial_k_slots()
            # Issue before the first barrier: nothing below waits on vmcnt.
            load_weights(Weights, weights, row_base, consumer_q)
            T.sync_warp()
            T.ds_read_format(
                q_shared[consumer_cols : 2 * consumer_cols, :],
                q_local,
            )
            T.s_waitcnt(0, flag="lgkmcnt")
            T.sync_warp()  # S_init
            if use_lds_overlay:
                T.sync_warp()  # wait until overlaid K ping is ready
            read_k_ping(k_ping_shared, k_ping_local)
            T.s_waitcnt(0, flag="lgkmcnt")
            # Weights are live from here on.  No global store has been
            # issued yet, so vmcnt(0) waits only for load_weights.
            T.s_waitcnt(0)

            if full_pairs > 0:
                T.sync_warp()  # S_ping(0)

                if full_pairs > 1:
                    for pair in T.Serial(full_pairs - 1, annotations={"tl.hcu_loop_unroll_disable": True} if use_s_barrier else None):
                        # Diagonal 1: B GEMM at P3 overlaps A read.
                        priority_2()
                        score_gemm(k_ping_local, q_local, scores)
                        T.sched_barrier()
                        # Diagonal 2 stays at P3 so the full LDS
                        # bundle can issue under A's GEMM window.
                        read_k_pong(k_pong_shared, k_pong_local)
                        T.sched_barrier()
                        priority_0()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            consumer_q,
                            start_min,
                            2 * pair,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_pong(pair)

                        priority_2()
                        score_gemm(k_pong_local, q_local, scores)
                        T.sched_barrier()
                        read_k_ping(k_ping_shared, k_ping_local)
                        T.sched_barrier()
                        priority_0()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            consumer_q,
                            start_min,
                            2 * pair + 1,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_ping(pair+1)

                final_ping = 2 * (full_pairs - 1)
                final_pong = final_ping + 1
                priority_2()
                score_gemm(k_ping_local, q_local, scores)
                T.sched_barrier()
                read_k_pong(k_pong_shared, k_pong_local)
                T.sched_barrier()
                priority_0()
                score_valu(scores_3d, reduced, weights)
                score_store(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    consumer_q,
                    start_min,
                    final_ping,
                )
                T.sched_barrier()
                T.s_waitcnt(0, flag="lgkmcnt")
                T.sync_warp()  # S_pong(final)

                if n_tiles % 2 != 0:
                    tail = 2 * full_pairs
                    priority_2()
                    score_gemm(k_pong_local, q_local, scores)
                    T.sched_barrier()
                    read_k_ping(k_ping_shared, k_ping_local)
                    T.sched_barrier()
                    priority_0()
                    score_valu(scores_3d, reduced, weights)
                    score_store(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        final_pong,
                    )
                    T.sched_barrier()
                    T.s_waitcnt(0, flag="lgkmcnt")
                    T.sync_warp()  # S_tail

                    priority_2()
                    score_gemm(k_ping_local, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        end_max,
                        tail,
                    )
                else:
                    priority_2()
                    score_gemm(k_pong_local, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        end_max,
                        final_pong,
                    )
            else:
                # n_tiles == 1
                T.sync_warp()  # S_tail
                priority_2()
                score_gemm(k_ping_local, q_local, scores)
                priority_0()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                score_store_boundary(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    consumer_q,
                    start_min,
                    end_max,
                    0,
                )

    @T.macro
    def consumer0_splitN(
        q_shared,
        k_ping_shared,
        k_pong_shared,
        q_local,
        k_ping_local,
        k_pong_local,
        scores,
        scores_3d,
        reduced,
        Weights,
        weights,
        logits,
        inv_scale,
        row_base,
        start_min,
        end_max,
        n_tiles,
        full_pairs,
    ):
        k_ping_lo = T.alloc_fragment([64, head_dim], T.bfloat16)
        k_ping_hi = T.alloc_fragment([64, head_dim], T.bfloat16)
        k_pong_lo = T.alloc_fragment([64, head_dim], T.bfloat16)
        k_pong_hi = T.alloc_fragment([64, head_dim], T.bfloat16)
        # Consumer A owns the first four waves of the logical
        # eight-wave FullCol layout.  Keep every load/read in this
        # explicit tx branch so TileLang sees the intended scope.
        if n_tiles > 0:
            release_initial_k_slots()
            # Issue before the first barrier: nothing below waits on vmcnt.
            load_weights(Weights, weights, row_base, 0)
            T.sync_warp()
            T.ds_read_format(q_shared[0:consumer_cols, :], q_local)
            T.s_waitcnt(0, flag="lgkmcnt")
            T.sync_warp()  # S_init
            if use_lds_overlay:
                T.sync_warp()  # wait until overlaid K ping is ready
            read_k_ping_split(k_ping_shared, k_ping_lo, k_ping_hi)
            T.s_waitcnt(0, flag="lgkmcnt")
            # Weights are live from here on.  No global store has been
            # issued yet, so vmcnt(0) waits only for load_weights.
            T.s_waitcnt(0)

            if full_pairs > 0:
                T.sync_warp()  # S_ping(0)

                if full_pairs > 1:
                    for pair in T.Serial(full_pairs - 1, annotations={"tl.hcu_loop_unroll_disable": True} if use_s_barrier else None):
                        # Consumer0 has the lower wave ids, so at equal
                        # readiness it naturally issues before consumer1.
                        # Start with GEMM, then place the complete next-K
                        # read in its MFMA window.
                        priority_2()
                        score_gemm(k_ping_lo, q_local, scores)
                        T.sched_barrier()
                        priority_0()
                        read_k_pong_split(k_pong_shared, k_pong_lo, k_pong_hi)
                        priority_1()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        priority_1()
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            0,
                            start_min,
                            2 * pair,
                            0,
                        )
                        priority_0()
                        score_gemm(k_ping_hi, q_local, scores)
                        priority_0()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            0,
                            start_min,
                            2 * pair,
                            64,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_pong(pair)

                        priority_2()
                        score_gemm(k_pong_lo, q_local, scores)
                        T.sched_barrier()
                        priority_0()
                        read_k_ping_split(k_ping_shared, k_ping_lo, k_ping_hi)
                        priority_1()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        priority_1()
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            0,
                            start_min,
                            2 * pair + 1,
                            0,
                        )
                        priority_0()
                        score_gemm(k_pong_hi, q_local, scores)
                        priority_0()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            0,
                            start_min,
                            2 * pair + 1,
                            64,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_ping(pair+1)

                final_ping = 2 * (full_pairs - 1)
                final_pong = final_ping + 1
                priority_2()
                score_gemm(k_ping_lo, q_local, scores)
                T.sched_barrier()
                priority_0()
                read_k_pong_split(k_pong_shared, k_pong_lo, k_pong_hi)
                priority_1()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                priority_1()
                score_store(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    0,
                    start_min,
                    final_ping,
                    0,
                )
                priority_0()
                score_gemm(k_ping_hi, q_local, scores)
                priority_0()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                score_store(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    0,
                    start_min,
                    final_ping,
                    64,
                )
                T.sched_barrier()
                T.s_waitcnt(0, flag="lgkmcnt")
                T.sync_warp()  # S_pong(final)

                if n_tiles % 2 != 0:
                    tail = 2 * full_pairs
                    priority_2()
                    score_gemm(k_pong_lo, q_local, scores)
                    T.sched_barrier()
                    priority_0()
                    read_k_ping_split(k_ping_shared, k_ping_lo, k_ping_hi)
                    priority_1()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    priority_1()
                    score_store(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        final_pong,
                        0,
                    )
                    priority_0()
                    score_gemm(k_pong_hi, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        final_pong,
                        64,
                    )
                    T.sched_barrier()
                    T.s_waitcnt(0, flag="lgkmcnt")
                    T.sync_warp()  # S_tail

                    priority_2()
                    score_gemm(k_ping_lo, q_local, scores)
                    priority_1()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    priority_1()
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        end_max,
                        tail,
                        0,
                    )
                    priority_0()
                    score_gemm(k_ping_hi, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        end_max,
                        tail,
                        64,
                    )
                else:
                    priority_2()
                    score_gemm(k_pong_lo, q_local, scores)
                    priority_1()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    priority_1()
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        end_max,
                        final_pong,
                        0,
                    )
                    priority_0()
                    score_gemm(k_pong_hi, q_local, scores)
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        0,
                        start_min,
                        end_max,
                        final_pong,
                        64,
                    )
            else:
                # n_tiles == 1
                T.sync_warp()  # S_tail
                priority_2()
                score_gemm(k_ping_lo, q_local, scores)
                priority_1()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                priority_1()
                score_store_boundary(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    0,
                    start_min,
                    end_max,
                    0,
                    0,
                )
                priority_0()
                score_gemm(k_ping_hi, q_local, scores)
                priority_0()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                score_store_boundary(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    0,
                    start_min,
                    end_max,
                    0,
                    64,
                )

    @T.macro
    def consumer1_splitN(
        q_shared,
        k_ping_shared,
        k_pong_shared,
        q_local,
        k_ping_local,
        k_pong_local,
        scores,
        scores_3d,
        reduced,
        Weights,
        weights,
        logits,
        inv_scale,
        row_base,
        start_min,
        end_max,
        n_tiles,
        full_pairs,
    ):
        k_ping_lo = T.alloc_fragment([64, head_dim], T.bfloat16)
        k_ping_hi = T.alloc_fragment([64, head_dim], T.bfloat16)
        k_pong_lo = T.alloc_fragment([64, head_dim], T.bfloat16)
        k_pong_hi = T.alloc_fragment([64, head_dim], T.bfloat16)
        # Consumer B owns the second four-wave FullCol slice and
        # stays one main-compute phase ahead of consumer A.
        if n_tiles > 0:
            release_initial_k_slots()
            # Issue before the first barrier: nothing below waits on vmcnt.
            load_weights(Weights, weights, row_base, consumer_q)
            T.sync_warp()
            T.ds_read_format(
                q_shared[consumer_cols : 2 * consumer_cols, :],
                q_local,
            )
            T.s_waitcnt(0, flag="lgkmcnt")
            T.sync_warp()  # S_init
            if use_lds_overlay:
                T.sync_warp()  # wait until overlaid K ping is ready
            read_k_ping_split(k_ping_shared, k_ping_lo, k_ping_hi)
            T.s_waitcnt(0, flag="lgkmcnt")
            # Weights are live from here on.  No global store has been
            # issued yet, so vmcnt(0) waits only for load_weights.
            T.s_waitcnt(0)

            if full_pairs > 0:
                T.sync_warp()  # S_ping(0)

                if full_pairs > 1:
                    for pair in T.Serial(full_pairs - 1, annotations={"tl.hcu_loop_unroll_disable": True} if use_s_barrier else None):
                        # Consumer1 has the higher wave ids.  Read the
                        # first half of next K before GEMM.  Keep VALU0
                        # and GEMM1 at P1, then drop the second-half K
                        # read and store0 to P0 so a stalled store wave
                        # does not suppress the opposite consumer.
                        priority_0()
                        T.ds_read_format(k_pong_shared[0:64, :], k_pong_lo)
                        T.sched_barrier()
                        priority_2()
                        score_gemm(k_ping_lo, q_local, scores)
                        priority_1()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        priority_1()
                        score_gemm(k_ping_hi, q_local, scores)
                        priority_0()
                        T.ds_read_format(k_pong_shared[64:128, :], k_pong_hi)
                        if bypass_l1:
                            T.abarrier_arrive(K_PONG_FREE_ABAR)
                        T.sched_barrier()
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            consumer_q,
                            start_min,
                            2 * pair,
                            0,
                        )
                        priority_0()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            consumer_q,
                            start_min,
                            2 * pair,
                            64,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_pong(pair)

                        priority_0()
                        T.ds_read_format(k_ping_shared[0:64, :], k_ping_lo)
                        T.sched_barrier()
                        priority_2()
                        score_gemm(k_pong_lo, q_local, scores)
                        priority_1()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        priority_1()
                        score_gemm(k_pong_hi, q_local, scores)
                        priority_0()
                        T.ds_read_format(k_ping_shared[64:128, :], k_ping_hi)
                        if bypass_l1:
                            T.abarrier_arrive(K_PING_FREE_ABAR)
                        T.sched_barrier()
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            consumer_q,
                            start_min,
                            2 * pair + 1,
                            0,
                        )
                        priority_0()
                        T.sched_barrier()
                        score_valu(scores_3d, reduced, weights)
                        score_store(
                            reduced,
                            inv_scale,
                            logits,
                            row_base,
                            consumer_q,
                            start_min,
                            2 * pair + 1,
                            64,
                        )
                        T.sched_barrier()
                        T.s_waitcnt(0, flag="lgkmcnt")
                        T.sync_warp()  # S_ping(pair+1)

                final_ping = 2 * (full_pairs - 1)
                final_pong = final_ping + 1
                priority_0()
                T.ds_read_format(k_pong_shared[0:64, :], k_pong_lo)
                T.sched_barrier()
                priority_2()
                score_gemm(k_ping_lo, q_local, scores)
                priority_1()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                priority_1()
                score_gemm(k_ping_hi, q_local, scores)
                priority_0()
                T.ds_read_format(k_pong_shared[64:128, :], k_pong_hi)
                if bypass_l1:
                    T.abarrier_arrive(K_PONG_FREE_ABAR)
                T.sched_barrier()
                score_store(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    consumer_q,
                    start_min,
                    final_ping,
                    0,
                )
                priority_0()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                score_store(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    consumer_q,
                    start_min,
                    final_ping,
                    64,
                )
                T.sched_barrier()
                T.s_waitcnt(0, flag="lgkmcnt")
                T.sync_warp()  # S_pong(final)

                if n_tiles % 2 != 0:
                    tail = 2 * full_pairs
                    priority_0()
                    T.ds_read_format(k_ping_shared[0:64, :], k_ping_lo)
                    T.sched_barrier()
                    priority_2()
                    score_gemm(k_pong_lo, q_local, scores)
                    priority_1()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    priority_1()
                    score_gemm(k_pong_hi, q_local, scores)
                    priority_0()
                    T.ds_read_format(k_ping_shared[64:128, :], k_ping_hi)
                    if bypass_l1:
                        T.abarrier_arrive(K_PING_FREE_ABAR)
                    T.sched_barrier()
                    score_store(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        final_pong,
                        0,
                    )
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        final_pong,
                        64,
                    )
                    T.sched_barrier()
                    T.s_waitcnt(0, flag="lgkmcnt")
                    T.sync_warp()  # S_tail

                    priority_2()
                    score_gemm(k_ping_lo, q_local, scores)
                    priority_1()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    priority_1()
                    score_gemm(k_ping_hi, q_local, scores)
                    priority_0()
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        end_max,
                        tail,
                        0,
                    )
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        end_max,
                        tail,
                        64,
                    )
                else:
                    priority_2()
                    score_gemm(k_pong_lo, q_local, scores)
                    priority_1()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    priority_1()
                    score_gemm(k_pong_hi, q_local, scores)
                    priority_0()
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        end_max,
                        final_pong,
                        0,
                    )
                    priority_0()
                    T.sched_barrier()
                    score_valu(scores_3d, reduced, weights)
                    score_store_boundary(
                        reduced,
                        inv_scale,
                        logits,
                        row_base,
                        consumer_q,
                        start_min,
                        end_max,
                        final_pong,
                        64,
                    )
            else:
                # n_tiles == 1
                T.sync_warp()  # S_tail
                priority_2()
                score_gemm(k_ping_lo, q_local, scores)
                priority_1()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                priority_1()
                score_gemm(k_ping_hi, q_local, scores)
                priority_0()
                score_store_boundary(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    consumer_q,
                    start_min,
                    end_max,
                    0,
                    0,
                )
                priority_0()
                T.sched_barrier()
                score_valu(scores_3d, reduced, weights)
                score_store_boundary(
                    reduced,
                    inv_scale,
                    logits,
                    row_base,
                    consumer_q,
                    start_min,
                    end_max,
                    0,
                    64,
                )

    consumer0_dispatch = consumer0_splitN if split_n128_compute else consumer0
    consumer1_dispatch = consumer1_splitN if split_n128_compute else consumer1

    @T.prim_func
    def mqa_prefill_wasp_weighted(
        Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
        K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
        Weights: T.Tensor([rows, heads], T.float32),  # type: ignore
        Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
        Starts: T.Tensor([rows], T.int32),  # type: ignore
        Ends: T.Tensor([rows], T.int32),  # type: ignore
        InvScale: T.float32,
    ):
        # Compile-time specialization selected from the actual row count.
        # The aligned path removes all tail-CTA row predicates; the
        # generic specialization keeps explicit protection for its tail.
        if rows_divisible:
            T.assume(rows % block_q == 0)
        q_blocks = T.ceildiv(rows, block_q)
        grid_size = q_blocks * split_n
        with T.Kernel(grid_size, threads=threads) as raw_bx:
            tx = T.get_thread_binding()
            # Dual-Die interleaving matching tilelang-hygon conv_int8.py:
            # even/odd raw CTAs map to the first/second half of the logical grid.
            bx = (
                T.if_then_else(
                    grid_size % 2 == 0,
                    (raw_bx % 2) * (grid_size // 2) + (raw_bx // 2),
                    raw_bx,
                )
                if dual_die
                else raw_bx
            )
            # Linear order: (M0,N0), (M0,N1), ..., (M1,N0), ... .  Grouping
            # the N splits of one M block was more robust for ragged ranges.
            q_block = bx // split_n
            split_id = bx % split_n
            row_base = q_block * block_q

            # Keep Q and K ping/pong in independent allocations only when
            # their combined footprint fits in the 128-KiB per-Die LDS budget.
            # Otherwise use one arena sized for max(Q, K ping+pong): Q is
            # dead after both consumers read it into VGPRs, so K can then
            # safely overlay it.
            q_rows = block_q * heads
            k_pair_rows = 2 * block_n
            if not use_lds_overlay:
                q_shared = T.alloc_shared([q_rows, head_dim], T.bfloat16)
                k_ping_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                k_pong_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
            else:
                shared_arena = T.alloc_shared(
                    [max(q_rows, k_pair_rows), head_dim], T.bfloat16
                )
                q_shared = T.decl_buffer(
                    [q_rows, head_dim],
                    T.bfloat16,
                    data=shared_arena.data,
                    elem_offset=0,
                    scope="shared",
                )
                k_ping_shared = T.decl_buffer(
                    [block_n, head_dim],
                    T.bfloat16,
                    data=shared_arena.data,
                    elem_offset=0,
                    scope="shared",
                )
                k_pong_shared = T.decl_buffer(
                    [block_n, head_dim],
                    T.bfloat16,
                    data=shared_arena.data,
                    elem_offset=block_n * head_dim,
                    scope="shared",
                )

            q_a_local = T.alloc_fragment([consumer_cols, head_dim], T.bfloat16)
            k_ping_a_local = T.alloc_fragment([block_n, head_dim], T.bfloat16)
            k_pong_a_local = T.alloc_fragment([block_n, head_dim], T.bfloat16)
            scores_a = T.alloc_fragment([score_rows, consumer_cols], T.float32)
            scores_a_3d = T.reshape(scores_a, (score_rows, consumer_q, heads))
            reduced_a = T.alloc_fragment([score_rows, consumer_q], T.float32)
            weights_a = T.alloc_fragment([consumer_q, heads], T.float32)

            q_b_local = T.alloc_fragment([consumer_cols, head_dim], T.bfloat16)
            k_ping_b_local = T.alloc_fragment([block_n, head_dim], T.bfloat16)
            k_pong_b_local = T.alloc_fragment([block_n, head_dim], T.bfloat16)
            scores_b = T.alloc_fragment([score_rows, consumer_cols], T.float32)
            scores_b_3d = T.reshape(scores_b, (score_rows, consumer_q, heads))
            reduced_b = T.alloc_fragment([score_rows, consumer_q], T.float32)
            weights_b = T.alloc_fragment([consumer_q, heads], T.float32)

            tile_context = T.alloc_local((4,), T.int32)
            if bypass_l1:
                T.abarrier_init(Q_READY_ABAR, 4)
                T.abarrier_init(K_PING_FREE_ABAR, 8)
                T.abarrier_init(K_PING_READY_ABAR, 4)
                T.abarrier_init(K_PONG_FREE_ABAR, 8)
                T.abarrier_init(K_PONG_READY_ABAR, 4)
                T.sync_warp()

            if tx < 256:
                T.set_max_nreg(producer_regs, 0)
                start_min_v = T.alloc_var(T.int32)
                end_max_v = T.alloc_var(T.int32)
                start_min_v = keys
                end_max_v = 0
                for qi in T.Serial(block_q):
                    if rows_divisible:
                        start_min_v = T.min(start_min_v, Starts[row_base + qi])
                        end_max_v = T.max(end_max_v, Ends[row_base + qi])
                    else:
                        if row_base + qi < rows:
                            start_min_v = T.min(start_min_v, Starts[row_base + qi])
                            end_max_v = T.max(end_max_v, Ends[row_base + qi])
                start_min = T.min(start_min_v, keys)
                end_max = T.min(end_max_v, keys)
                global_n_tiles = T.ceildiv(end_max - start_min, block_n)
                split_begin = global_n_tiles * split_id // split_n
                split_end = global_n_tiles * (split_id + 1) // split_n
                split_start_min = start_min + split_begin * block_n
                n_tiles = split_end - split_begin
                full_pairs = n_tiles // 2
                padded_range = n_tiles * block_n
                tile_phase = 0
                if n_tile_phases > 1:
                    has_partial_tail = split_start_min + padded_range > end_max
                    phased_n_tiles = T.if_then_else(
                        has_partial_tail, n_tiles - 1, n_tiles
                    )
                    tile_phase = T.min(
                        T.bitwise_and(q_block, n_tile_phases - 1)
                        * n_tiles
                        // n_tile_phases,
                        T.max(phased_n_tiles - 1, 0),
                    )
                else:
                    phased_n_tiles = n_tiles
                phased_start_min = split_start_min + tile_phase * block_n
                phased_range = phased_n_tiles * block_n
                phased_wrap_end = split_start_min + phased_range
                if n_tile_phases > 1:
                    last_tile_idx = n_tiles - 1
                    logical_boundary_start = split_start_min + last_tile_idx * block_n
                    traversal_boundary_start = tile_row(
                        phased_start_min,
                        last_tile_idx,
                        phased_wrap_end,
                        phased_range,
                    )
                    boundary_start = T.if_then_else(
                        has_partial_tail,
                        logical_boundary_start,
                        traversal_boundary_start,
                    )
                else:
                    boundary_start = tile_row(
                        phased_start_min,
                        n_tiles - 1,
                        phased_wrap_end,
                        phased_range,
                    )
                tile_context[0] = phased_start_min
                tile_context[1] = phased_wrap_end
                tile_context[2] = phased_range
                tile_context[3] = boundary_start
                # The range reduction is uniform, but its fragment result
                # arrives in a VGPR.  Scalarize it once for the producer so
                # loop/tail control and MLS address updates stay on SALU.
                producer_start_min = T.call_pure_extern(
                    "__builtin_amdgcn_readfirstlane",
                    phased_start_min,
                    dtype="int32",
                )
                producer_wrap_end = T.call_pure_extern(
                    "__builtin_amdgcn_readfirstlane",
                    tile_context[1],
                    dtype="int32",
                )
                producer_wrap_span = T.call_pure_extern(
                    "__builtin_amdgcn_readfirstlane",
                    tile_context[2],
                    dtype="int32",
                )
                producer_boundary_start = T.call_pure_extern(
                    "__builtin_amdgcn_readfirstlane",
                    tile_context[3],
                    dtype="int32",
                )
                producer_n_tiles = T.call_pure_extern(
                    "__builtin_amdgcn_readfirstlane", n_tiles, dtype="int32"
                )
                producer_full_pairs = producer_n_tiles // 2
                # Keep the conditional wrap out of matrix_load's address
                # expression: HCU MLS codegen requires a named scalar
                # origin and otherwise inlines the Select statement into
                # make_array(), producing invalid C++.
                k_row = T.alloc_var(T.int32)
                ping_phase = T.alloc_var(T.int32)
                pong_phase = T.alloc_var(T.int32)
                ping_phase = 0
                pong_phase = 0

                # Producer address generation and matrix_load issue are on
                # the critical path for both consumer groups.
                priority_3()
                # Producer owns the single Q global->LDS transfer.  The
                # first barrier publishes Q to both consumer groups.
                if producer_n_tiles > 0:
                    if bypass_l1:
                        T.abarrier_seq(Q_READY_ABAR)
                    T.matrix_load(
                        Q[row_base * heads, 0],
                        q_shared,
                        boundary=(not rows_divisible, False),
                        bypass_l1=bypass_l1,
                    )
                    if bypass_l1:
                        T.abarrier_arrive(Q_READY_ABAR)

                    if producer_full_pairs > 0:
                        # Put K ping(0) in flight behind the four older Q
                        # requests. vmcnt(2) / Q_READY_ABAR publishes Q without
                        # waiting for K ping(0), so consumer Q reads overlap
                        # the first cold K miss.
                        if not use_lds_overlay:
                            k_row = tile_row(
                                producer_start_min,
                                0,
                                producer_wrap_end,
                                producer_wrap_span,
                            )
                            if bypass_l1:
                                wait_k_free(K_PING_FREE_ABAR, ping_phase)
                                T.abarrier_seq(K_PING_READY_ABAR)
                            T.matrix_load(
                                K[k_row, 0],
                                k_ping_shared,
                                boundary=(False, False),
                                bypass_l1=bypass_l1,
                            )
                            if bypass_l1:
                                T.abarrier_arrive(K_PING_READY_ABAR)
                            T.sched_barrier()
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", Q_READY_ABAR, 0, dtype="void")
                            else:
                                T.s_waitcnt(2)
                            T.sync_warp()  # Q ready
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", K_PING_READY_ABAR, ping_phase, dtype="void")
                                ping_phase = ping_phase ^ 1
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()  # S_init: K ping(0) ready
                        else:
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", Q_READY_ABAR, 0, dtype="void")
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()  # Q ready
                            T.sync_warp()  # Q consumers released LDS
                            k_row = tile_row(
                                producer_start_min,
                                0,
                                producer_wrap_end,
                                producer_wrap_span,
                            )
                            if bypass_l1:
                                wait_k_free(K_PING_FREE_ABAR, ping_phase)
                                T.abarrier_seq(K_PING_READY_ABAR)
                            T.matrix_load(
                                K[k_row, 0],
                                k_ping_shared,
                                boundary=(False, False),
                                bypass_l1=bypass_l1,
                            )
                            if bypass_l1:
                                T.abarrier_arrive(K_PING_READY_ABAR)
                            T.sched_barrier()
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", K_PING_READY_ABAR, ping_phase, dtype="void")
                                ping_phase = ping_phase ^ 1
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()  # S_init: K ping(0) ready

                        # Pong(0) supplies S_ping(0). Later non-final pairs
                        # retain the original ping/pong barrier protocol.
                        final_ping = 2 * (producer_full_pairs - 1)
                        final_pong = final_ping + 1
                        if producer_full_pairs > 1:
                            k_row = tile_row(
                                producer_start_min,
                                1,
                                producer_wrap_end,
                                producer_wrap_span,
                            )
                            if bypass_l1:
                                wait_k_free(K_PONG_FREE_ABAR, pong_phase)
                                T.abarrier_seq(K_PONG_READY_ABAR)
                            T.matrix_load(
                                K[k_row, 0],
                                k_pong_shared,
                                boundary=(False, False),
                                bypass_l1=bypass_l1,
                            )
                            if bypass_l1:
                                T.abarrier_arrive(K_PONG_READY_ABAR)
                            T.sched_barrier()
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", K_PONG_READY_ABAR, pong_phase, dtype="void")
                                pong_phase = pong_phase ^ 1
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()

                            if producer_full_pairs > 2:
                                for pair_offset in T.Serial(producer_full_pairs - 2):
                                    pair = pair_offset + 1
                                    k_row = tile_row(
                                        producer_start_min,
                                        2 * pair,
                                        producer_wrap_end,
                                        producer_wrap_span,
                                    )
                                    if bypass_l1:
                                        wait_k_free(K_PING_FREE_ABAR, ping_phase)
                                        T.abarrier_seq(K_PING_READY_ABAR)
                                    T.matrix_load(
                                        K[k_row, 0],
                                        k_ping_shared,
                                        boundary=(False, False),
                                        bypass_l1=bypass_l1,
                                    )
                                    if bypass_l1:
                                        T.abarrier_arrive(K_PING_READY_ABAR)
                                    T.sched_barrier()
                                    if bypass_l1:
                                        T.call_extern("tl::abarrier_wait_poll", K_PING_READY_ABAR, ping_phase, dtype="void")
                                        ping_phase = ping_phase ^ 1
                                    else:
                                        T.s_waitcnt(0)
                                    T.sync_warp()

                                    k_row = tile_row(
                                        producer_start_min,
                                        2 * pair + 1,
                                        producer_wrap_end,
                                        producer_wrap_span,
                                    )
                                    if bypass_l1:
                                        wait_k_free(K_PONG_FREE_ABAR, pong_phase)
                                        T.abarrier_seq(K_PONG_READY_ABAR)
                                    T.matrix_load(
                                        K[k_row, 0],
                                        k_pong_shared,
                                        boundary=(False, False),
                                        bypass_l1=bypass_l1,
                                    )
                                    if bypass_l1:
                                        T.abarrier_arrive(K_PONG_READY_ABAR)
                                    T.sched_barrier()
                                    if bypass_l1:
                                        T.call_extern("tl::abarrier_wait_poll", K_PONG_READY_ABAR, pong_phase, dtype="void")
                                        pong_phase = pong_phase ^ 1
                                    else:
                                        T.s_waitcnt(0)
                                    T.sync_warp()

                            # The final ping also exists exactly when there
                            # is more than one full pair.  Keep it in this
                            # existing branch instead of testing the same
                            # uniform condition again below.
                            k_row = tile_row(
                                producer_start_min,
                                final_ping,
                                producer_wrap_end,
                                producer_wrap_span,
                            )
                            if bypass_l1:
                                wait_k_free(K_PING_FREE_ABAR, ping_phase)
                                T.abarrier_seq(K_PING_READY_ABAR)
                            T.matrix_load(
                                K[k_row, 0],
                                k_ping_shared,
                                boundary=(False, False),
                                bypass_l1=bypass_l1,
                            )
                            if bypass_l1:
                                T.abarrier_arrive(K_PING_READY_ABAR)
                            T.sched_barrier()
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", K_PING_READY_ABAR, ping_phase, dtype="void")
                                ping_phase = ping_phase ^ 1
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()

                        # Final pair is outside the steady loop.  Odd tile
                        # counts have a normal pong followed by the boundary
                        # ping; even counts end directly on the boundary pong.
                        # Keep that distinction in the one parity branch the
                        # pipeline already needs for its extra tail request.
                        if producer_n_tiles % 2 != 0:
                            k_row = tile_row(
                                producer_start_min,
                                final_pong,
                                producer_wrap_end,
                                producer_wrap_span,
                            )
                            if bypass_l1:
                                wait_k_free(K_PONG_FREE_ABAR, pong_phase)
                                T.abarrier_seq(K_PONG_READY_ABAR)
                            T.matrix_load(
                                K[k_row, 0],
                                k_pong_shared,
                                boundary=(True, False),
                                bypass_l1=bypass_l1,
                            )
                            if bypass_l1:
                                T.abarrier_arrive(K_PONG_READY_ABAR)
                            T.sched_barrier()
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", K_PONG_READY_ABAR, pong_phase, dtype="void")
                                pong_phase = pong_phase ^ 1
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()

                            # The odd single-ping tail is the only boundary
                            # load on this path.  S_pong(final) publishes it.
                            k_row = producer_boundary_start
                            if bypass_l1:
                                wait_k_free(K_PING_FREE_ABAR, ping_phase)
                                T.abarrier_seq(K_PING_READY_ABAR)
                            T.matrix_load(
                                K[k_row, 0],
                                k_ping_shared,
                                boundary=(True, False),
                                bypass_l1=bypass_l1,
                            )
                            if bypass_l1:
                                T.abarrier_arrive(K_PING_READY_ABAR)
                            T.sched_barrier()
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", K_PING_READY_ABAR, ping_phase, dtype="void")
                                ping_phase = ping_phase ^ 1
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()
                            T.sync_warp()  # S_tail: consumers finished read
                        else:
                            k_row = producer_boundary_start
                            if bypass_l1:
                                wait_k_free(K_PONG_FREE_ABAR, pong_phase)
                                T.abarrier_seq(K_PONG_READY_ABAR)
                            T.matrix_load(
                                K[k_row, 0],
                                k_pong_shared,
                                boundary=(True, False),
                                bypass_l1=bypass_l1,
                            )
                            if bypass_l1:
                                T.abarrier_arrive(K_PONG_READY_ABAR)
                            T.sched_barrier()
                            if bypass_l1:
                                T.call_extern("tl::abarrier_wait_poll", K_PONG_READY_ABAR, pong_phase, dtype="void")
                                pong_phase = pong_phase ^ 1
                            else:
                                T.s_waitcnt(0)
                            T.sync_warp()
                            # No next ping load, but consumers still use
                            # S_pong(final) before their final pong GEMM.
                            T.sync_warp()
                    else:
                        # n_tiles == 1 keeps the boundary K request after
                        # Q because its MLS filter is dynamically formed.
                        if bypass_l1:
                            T.call_extern("tl::abarrier_wait_poll", Q_READY_ABAR, 0, dtype="void")
                        else:
                            T.s_waitcnt(0)
                        T.sync_warp()  # Q ready
                        if use_lds_overlay:
                            T.sync_warp()  # Q consumers released LDS
                        k_row = producer_boundary_start
                        if bypass_l1:
                            wait_k_free(K_PING_FREE_ABAR, ping_phase)
                            T.abarrier_seq(K_PING_READY_ABAR)
                        T.matrix_load(
                            K[k_row, 0],
                            k_ping_shared,
                            boundary=(True, False),
                            bypass_l1=bypass_l1,
                        )
                        if bypass_l1:
                            T.abarrier_arrive(K_PING_READY_ABAR)
                        T.sched_barrier()
                        if bypass_l1:
                            T.call_extern("tl::abarrier_wait_poll", K_PING_READY_ABAR, ping_phase, dtype="void")
                            ping_phase = ping_phase ^ 1
                        else:
                            T.s_waitcnt(0)
                        T.sync_warp()  # S_init
                        T.sync_warp()  # S_tail

            elif tx < consumer_split:
                T.set_max_nreg(consumer_regs, 0)
                start_min_v = T.alloc_var(T.int32)
                end_max_v = T.alloc_var(T.int32)
                start_min_v = keys
                end_max_v = 0
                for qi in T.Serial(block_q):
                    if rows_divisible:
                        start_min_v = T.min(start_min_v, Starts[row_base + qi])
                        end_max_v = T.max(end_max_v, Ends[row_base + qi])
                    else:
                        if row_base + qi < rows:
                            start_min_v = T.min(start_min_v, Starts[row_base + qi])
                            end_max_v = T.max(end_max_v, Ends[row_base + qi])
                start_min = T.min(start_min_v, keys)
                end_max = T.min(end_max_v, keys)
                global_n_tiles = T.ceildiv(end_max - start_min, block_n)
                split_begin = global_n_tiles * split_id // split_n
                split_end = global_n_tiles * (split_id + 1) // split_n
                split_start_min = start_min + split_begin * block_n
                n_tiles = split_end - split_begin
                full_pairs = n_tiles // 2
                padded_range = n_tiles * block_n
                tile_phase = 0
                if n_tile_phases > 1:
                    has_partial_tail = split_start_min + padded_range > end_max
                    phased_n_tiles = T.if_then_else(
                        has_partial_tail, n_tiles - 1, n_tiles
                    )
                    tile_phase = T.min(
                        T.bitwise_and(q_block, n_tile_phases - 1)
                        * n_tiles
                        // n_tile_phases,
                        T.max(phased_n_tiles - 1, 0),
                    )
                else:
                    phased_n_tiles = n_tiles
                phased_start_min = split_start_min + tile_phase * block_n
                phased_range = phased_n_tiles * block_n
                phased_wrap_end = split_start_min + phased_range
                if n_tile_phases > 1:
                    last_tile_idx = n_tiles - 1
                    logical_boundary_start = split_start_min + last_tile_idx * block_n
                    traversal_boundary_start = tile_row(
                        phased_start_min,
                        last_tile_idx,
                        phased_wrap_end,
                        phased_range,
                    )
                    boundary_start = T.if_then_else(
                        has_partial_tail,
                        logical_boundary_start,
                        traversal_boundary_start,
                    )
                else:
                    boundary_start = tile_row(
                        phased_start_min,
                        n_tiles - 1,
                        phased_wrap_end,
                        phased_range,
                    )
                tile_context[0] = phased_start_min
                tile_context[1] = phased_wrap_end
                tile_context[2] = phased_range
                tile_context[3] = boundary_start
                T.assume(start_min >= 0)
                T.assume(end_max <= keys)
                consumer0_dispatch(
                    q_shared,
                    k_ping_shared,
                    k_pong_shared,
                    q_a_local,
                    k_ping_a_local,
                    k_pong_a_local,
                    scores_a,
                    scores_a_3d,
                    reduced_a,
                    Weights,
                    weights_a,
                    Logits,
                    InvScale,
                    row_base,
                    tile_context,
                    end_max,
                    n_tiles,
                    full_pairs,
                )
            else:
                T.set_max_nreg(consumer_regs, 0)
                start_min_v = T.alloc_var(T.int32)
                end_max_v = T.alloc_var(T.int32)
                start_min_v = keys
                end_max_v = 0
                for qi in T.Serial(block_q):
                    if rows_divisible:
                        start_min_v = T.min(start_min_v, Starts[row_base + qi])
                        end_max_v = T.max(end_max_v, Ends[row_base + qi])
                    else:
                        if row_base + qi < rows:
                            start_min_v = T.min(start_min_v, Starts[row_base + qi])
                            end_max_v = T.max(end_max_v, Ends[row_base + qi])
                start_min = T.min(start_min_v, keys)
                end_max = T.min(end_max_v, keys)
                global_n_tiles = T.ceildiv(end_max - start_min, block_n)
                split_begin = global_n_tiles * split_id // split_n
                split_end = global_n_tiles * (split_id + 1) // split_n
                split_start_min = start_min + split_begin * block_n
                n_tiles = split_end - split_begin
                full_pairs = n_tiles // 2
                padded_range = n_tiles * block_n
                tile_phase = 0
                if n_tile_phases > 1:
                    has_partial_tail = split_start_min + padded_range > end_max
                    phased_n_tiles = T.if_then_else(
                        has_partial_tail, n_tiles - 1, n_tiles
                    )
                    tile_phase = T.min(
                        T.bitwise_and(q_block, n_tile_phases - 1)
                        * n_tiles
                        // n_tile_phases,
                        T.max(phased_n_tiles - 1, 0),
                    )
                else:
                    phased_n_tiles = n_tiles
                phased_start_min = split_start_min + tile_phase * block_n
                phased_range = phased_n_tiles * block_n
                phased_wrap_end = split_start_min + phased_range
                if n_tile_phases > 1:
                    last_tile_idx = n_tiles - 1
                    logical_boundary_start = split_start_min + last_tile_idx * block_n
                    traversal_boundary_start = tile_row(
                        phased_start_min,
                        last_tile_idx,
                        phased_wrap_end,
                        phased_range,
                    )
                    boundary_start = T.if_then_else(
                        has_partial_tail,
                        logical_boundary_start,
                        traversal_boundary_start,
                    )
                else:
                    boundary_start = tile_row(
                        phased_start_min,
                        n_tiles - 1,
                        phased_wrap_end,
                        phased_range,
                    )
                tile_context[0] = phased_start_min
                tile_context[1] = phased_wrap_end
                tile_context[2] = phased_range
                tile_context[3] = boundary_start
                T.assume(start_min >= 0)
                T.assume(end_max <= keys)
                consumer1_dispatch(
                    q_shared,
                    k_ping_shared,
                    k_pong_shared,
                    q_b_local,
                    k_ping_b_local,
                    k_pong_b_local,
                    scores_b,
                    scores_b_3d,
                    reduced_b,
                    Weights,
                    weights_b,
                    Logits,
                    InvScale,
                    row_base,
                    tile_context,
                    end_max,
                    n_tiles,
                    full_pairs,
                )

    return mqa_prefill_wasp_weighted
