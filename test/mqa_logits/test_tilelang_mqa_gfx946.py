# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Weighted non-QSA MQA prefill regression tests."""

import pytest
import torch

pytest.importorskip("tilelang")

from boltops.mqa_logits import tilelang_mqa_logits
from boltops.utility.arch_info import get_device_info


GPU_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA/HIP device is required"
)


def _is_gfx946_device() -> bool:
    return torch.cuda.is_available() and str(get_device_info("cuda").arch).startswith("gfx946")


GFX946_REQUIRED = pytest.mark.skipif(
    not _is_gfx946_device(), reason="the gfx946 non-QSA WASP path requires gfx946"
)


def _reference(q, k, weights, starts, ends, scales=None):
    q_cpu = q.cpu().float()
    k_cpu = k.cpu().float()
    w_cpu = weights.cpu().float()
    ref = torch.relu(torch.einsum("mhd,nd->mnh", q_cpu, k_cpu))
    ref = (ref * w_cpu.unsqueeze(1)).sum(-1)
    if scales is not None:
        ref = ref * scales.cpu().float().view(1, -1)
    ref = ref.cuda()
    cols = torch.arange(k.shape[0], device="cuda")[None, :]
    return ref.masked_fill(
        (cols < starts[:, None]) | (cols >= ends[:, None]), -float("inf")
    )


@GPU_REQUIRED
@GFX946_REQUIRED
@pytest.mark.parametrize("heads", [4, 8, 32, 64])
def test_gfx946_bf16_weighted_prefill_ragged(heads: int):
    rows, keys = 8, 257
    generator = torch.Generator(device="cpu").manual_seed(100 + heads)
    q = torch.randn(rows, heads, 128, generator=generator).to(torch.bfloat16).cuda()
    k = torch.randn(keys, 128, generator=generator).to(torch.bfloat16).cuda()
    weights = torch.randn(rows, heads, generator=generator).cuda()
    starts = torch.tensor([0, 3, 11, 17, 0, 7, 13, 29], dtype=torch.int32, device="cuda")
    ends = torch.tensor([257, 250, 240, 129, 128, 257, 89, 257], dtype=torch.int32, device="cuda")

    out = tilelang_mqa_logits(q, k, None, weights, starts, ends)
    ref = _reference(q, k, weights, starts, ends)
    finite = torch.isfinite(ref)
    torch.testing.assert_close(out[finite], ref[finite], atol=2e-2, rtol=2e-2)
    assert torch.equal(torch.isfinite(out), finite)


@GPU_REQUIRED
@GFX946_REQUIRED
@pytest.mark.parametrize("heads", [4, 32])
def test_gfx946_fp8_weighted_prefill_applies_key_scales(heads: int):
    rows, keys = 8, 257
    generator = torch.Generator(device="cpu").manual_seed(211 + heads)
    q = torch.randn(rows, heads, 128, generator=generator).to(torch.float8_e4m3fn).cuda()
    k = torch.randn(keys, 128, generator=generator).to(torch.float8_e4m3fn).cuda()
    weights = torch.randn(rows, heads, generator=generator).cuda()
    scales = (0.25 + torch.rand(keys, generator=generator)).cuda()
    starts = torch.tensor([0, 3, 11, 17, 0, 7, 13, 29], dtype=torch.int32, device="cuda")
    ends = torch.tensor([257, 250, 240, 129, 128, 257, 89, 257], dtype=torch.int32, device="cuda")

    out = tilelang_mqa_logits(q, k, scales, weights, starts, ends)
    ref = _reference(q, k, weights, starts, ends, scales)
    finite = torch.isfinite(ref)
    torch.testing.assert_close(out[finite], ref[finite], atol=3e-2, rtol=3e-2)
    assert torch.equal(torch.isfinite(out), finite)


@GPU_REQUIRED
@GFX946_REQUIRED
def test_gfx946_fp8_weighted_prefill_h32_fused_valu_default():
    """H=32 FP8 public dispatch exercises fused-VALU (block_q=8, block_n=64) across full and partial tiles."""
    rows, keys, heads = 13, 257, 32
    generator = torch.Generator(device="cpu").manual_seed(337)
    q = torch.randn(rows, heads, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    k = torch.randn(keys, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    weights = torch.randn(rows, heads, generator=generator).cuda()
    scales = (0.25 + torch.rand(keys, generator=generator)).cuda()
    scales[::19] = 0.0
    starts = torch.tensor(
        [0, 5, 13, 0, 64, 17, 3, 128, 0, 31, 7, 19, 129],
        dtype=torch.int32,
        device="cuda",
    )
    ends = torch.tensor(
        [257, 250, 200, 0, 192, 129, 64, 257, 63, 257, 135, 19, 257],
        dtype=torch.int32,
        device="cuda",
    )

    out = tilelang_mqa_logits(q, k, scales, weights, starts, ends)
    ref = _reference(q, k, weights, starts, ends, scales)
    finite = torch.isfinite(ref)
    torch.testing.assert_close(out[finite], ref[finite], atol=3e-2, rtol=3e-2)
    assert torch.equal(torch.isfinite(out), finite)


@GPU_REQUIRED
@GFX946_REQUIRED
@pytest.mark.parametrize(
    "rows,keys",
    [
        (4, 512),
        (23, 512),
        (205, 577),
        (512, 512),
        (1057, 512),
    ],
)
def test_gfx946_fp8_weighted_prefill_h32_representative_shapes(rows: int, keys: int):
    """Representative H=32 FP8 shapes across all row tiers with ragged spans."""
    heads = 32
    generator = torch.Generator(device="cpu").manual_seed(401 + rows)
    q = torch.randn(rows, heads, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    k = torch.randn(keys, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    weights = (torch.randn(rows, heads, generator=generator) * 0.5).cuda()
    scales = (0.25 + torch.rand(keys, generator=generator)).cuda()
    scales[::23] = 0.0
    rid = torch.arange(rows, dtype=torch.int32)
    starts = (rid * 11) % max(1, keys // 4)
    ends = starts + ((keys - starts) * ((rid % 5) + 1)) // 5
    ends[rid % 13 == 0] = starts[rid % 13 == 0]
    starts = starts.cuda()
    ends = ends.cuda()

    out = tilelang_mqa_logits(q, k, scales, weights, starts, ends)
    ref = _reference(q, k, weights, starts, ends, scales)
    finite = torch.isfinite(ref)
    torch.testing.assert_close(out[finite], ref[finite], atol=3e-2, rtol=3e-2)
    assert torch.equal(torch.isfinite(out), finite)


@GPU_REQUIRED
@GFX946_REQUIRED
@pytest.mark.parametrize("keys", [37, 64, 128, 192, 193])
def test_gfx946_fp8_weighted_prefill_k_tile_corners(keys: int):
    """Single K-tile, exact even/odd K-tiles, partial boundary, and empty/single-key rows."""
    rows, heads = 11, 32
    generator = torch.Generator(device="cpu").manual_seed(503 + keys)
    q = torch.randn(rows, heads, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    k = torch.randn(keys, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    weights = (torch.randn(rows, heads, generator=generator) * 0.5).cuda()
    scales = (0.25 + torch.rand(keys, generator=generator)).cuda()
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    starts[0], ends[0] = 0, 0
    starts[1], ends[1] = keys - 1, keys

    out = tilelang_mqa_logits(q, k, scales, weights, starts, ends)
    ref = _reference(q, k, weights, starts, ends, scales)
    finite = torch.isfinite(ref)
    torch.testing.assert_close(out[finite], ref[finite], atol=3e-2, rtol=3e-2)
    assert torch.equal(torch.isfinite(out), finite)


@GPU_REQUIRED
@GFX946_REQUIRED
def test_gfx946_fp8_weighted_prefill_signed_noncontiguous_and_dout():
    """Signed weights, strided inputs, zero scales, D_out reuse, and effective_range checks."""
    rows, keys, heads = 19, 131, 32
    q = torch.ones(rows, heads, 256, device="cuda").to(torch.float8_e4m3fn)[..., ::2]
    k = torch.ones(keys, 256, device="cuda").to(torch.float8_e4m3fn)[:, ::2]
    weights = torch.full((rows, heads * 2), -0.125, device="cuda")[:, ::2]
    scales = torch.linspace(0.0, 2.0, keys * 2, device="cuda")[::2]
    starts = torch.zeros(rows * 2, device="cuda", dtype=torch.int64)[::2]
    ends = torch.full((rows * 2,), keys, device="cuda", dtype=torch.int64)[::2]
    dest = torch.full((rows, keys), 999.0, device="cuda", dtype=torch.float32)

    out = tilelang_mqa_logits(
        q, k, scales, weights, starts, ends, D_out=dest, effective_range=keys
    )
    assert out.data_ptr() == dest.data_ptr()
    expected = (-512.0 * scales)[None, :].expand(rows, -1)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
    assert (out[:, 1:] < 0).all()

    for bad_hint in (0, keys + 1):
        with pytest.raises(ValueError, match="effective_range"):
            tilelang_mqa_logits(q, k, scales, weights, starts, ends, effective_range=bad_hint)


@GPU_REQUIRED
@GFX946_REQUIRED
@pytest.mark.slow
@pytest.mark.parametrize("rows,keys", [(4, 16384), (205, 8192), (1057, 15872)])
def test_gfx946_fp8_weighted_prefill_h32_long_k(rows: int, keys: int):
    """Long-K representative H=32 FP8 prefill shapes."""
    heads = 32
    generator = torch.Generator(device="cpu").manual_seed(709 + rows)
    q = torch.randn(rows, heads, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    k = torch.randn(keys, 128, generator=generator).clamp(-4, 4).to(torch.float8_e4m3fn).cuda()
    weights = (torch.randn(rows, heads, generator=generator) * 0.5).cuda()
    scales = (0.25 + torch.rand(keys, generator=generator)).cuda()
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.full((rows,), keys, dtype=torch.int32, device="cuda")

    out = tilelang_mqa_logits(q, k, scales, weights, starts, ends)
    ref = _reference(q, k, weights, starts, ends, scales)
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@GPU_REQUIRED
@GFX946_REQUIRED
def test_gfx946_fp8_weighted_prefill_degenerate_and_masked_corners():
    """Degenerate shapes (0/1), all-empty spans (n_tiles=0), high-offset spans, and ReLU-zeroing."""
    heads = 32

    # 1. Zero-size rows or keys.
    for rows, keys in ((0, 64), (8, 0)):
        q = torch.empty(rows, heads, 128, device="cuda", dtype=torch.float8_e4m3fn)
        k = torch.empty(keys, 128, device="cuda", dtype=torch.float8_e4m3fn)
        weights = torch.empty(rows, heads, device="cuda", dtype=torch.float32)
        scales = torch.empty(keys, device="cuda", dtype=torch.float32)
        starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
        ends = torch.zeros(rows, device="cuda", dtype=torch.int32)
        out = tilelang_mqa_logits(q, k, scales, weights, starts, ends)
        assert out.shape == (rows, keys) and out.dtype == torch.float32

    # 2. Single-row, single-key minimum non-empty shape.
    q1 = torch.ones(1, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    k1 = torch.ones(1, 128, device="cuda").to(torch.float8_e4m3fn)
    w1 = torch.full((1, heads), 0.25, device="cuda", dtype=torch.float32)
    s1 = torch.tensor([1.5], device="cuda", dtype=torch.float32)
    st1 = torch.tensor([0], device="cuda", dtype=torch.int32)
    en1 = torch.tensor([1], device="cuda", dtype=torch.int32)
    out1 = tilelang_mqa_logits(q1, k1, s1, w1, st1, en1)
    ref1 = _reference(q1, k1, w1, st1, en1, s1)
    torch.testing.assert_close(out1, ref1, atol=1e-2, rtol=1e-2)

    # 3. All-empty spans (exercises n_tiles == 0 path -> all -inf).
    rows, keys = 9, 257
    q = torch.ones(rows, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.full((keys, 128), -1.0, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.full((rows, heads), 2.0, device="cuda", dtype=torch.float32)
    scales = torch.full((keys,), 1.25, device="cuda", dtype=torch.float32)
    empty_pos = torch.full((rows,), 64, device="cuda", dtype=torch.int32)
    out_empty = tilelang_mqa_logits(q, k, scales, weights, empty_pos, empty_pos)
    assert torch.isneginf(out_empty).all()

    # 4. High-offset valid window with all-negative Q.K (ReLU zeroes valid entries).
    starts = torch.full((rows,), 193, device="cuda", dtype=torch.int32)
    ends = torch.full((rows,), keys, device="cuda", dtype=torch.int32)
    out_zero = tilelang_mqa_logits(q, k, scales, weights, starts, ends)
    valid = torch.arange(keys, device="cuda")[None, :] >= starts[:, None]
    assert torch.equal(out_zero[valid], torch.zeros_like(out_zero[valid]))
    assert torch.isneginf(out_zero[~valid]).all()


@GPU_REQUIRED
@GFX946_REQUIRED
@pytest.mark.parametrize("use_fp8", [False, True])
def test_gfx946_qsa_mqa_prefill_via_uniform_weights(use_fp8: bool):
    """qsa_mqa_prefill reuses weighted kernels with uniform 1/score_scale weights."""
    from boltops.mqa_logits.tilelang.kernels.gfx946.mqa import qsa_mqa_prefill

    rows, keys, heads = 13, 257, 32
    generator = torch.Generator(device="cpu").manual_seed(811 + int(use_fp8))
    dtype = torch.float8_e4m3fn if use_fp8 else torch.bfloat16
    q = torch.randn(rows, heads, 128, generator=generator).clamp(-4, 4).to(dtype).cuda()
    k = torch.randn(keys, 1, 128, generator=generator).clamp(-4, 4).to(dtype).cuda()
    scales = (0.25 + torch.rand(keys, generator=generator)).cuda() if use_fp8 else None
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    ends[0] = 0

    out = qsa_mqa_prefill(q, k, starts, ends, score_scale=1.0, kv_scales=scales)
    ones = torch.ones((rows, heads), dtype=torch.float32, device="cuda")
    ref = _reference(q, k[:, 0], ones, starts, ends, scales)
    finite = torch.isfinite(ref)
    torch.testing.assert_close(out[finite], ref[finite], atol=3e-2, rtol=3e-2)
    assert torch.equal(torch.isfinite(out), finite)
