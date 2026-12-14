import torch

from deep_select import topk_fp16


def _fp16_order_key(bits: int) -> int:
    if (bits & 0x7FFF) > 0x7C00:
        bits = 0xFC00
    return (bits ^ (0xFFFF if (bits & 0x8000) else 0x8000)) & 0xFFFF


def _ref_row_topk_fp16(
    row_bits: list[int],
    topk: int,
    nvp: int,
    force_begin: int,
    force_end: int,
) -> tuple[list[int], int]:
    if nvp <= topk:
        return list(range(nvp)) + [-1] * (topk - nvp), nvp

    def pack(idx: int) -> int:
        return (_fp16_order_key(row_bits[idx]) << 16) | (0xFFFF - idx)

    forced = list(range(force_begin)) + list(range(nvp - force_end, nvp))
    interior = list(range(force_begin, nvp - force_end))
    rem = topk - len(forced)
    if rem > 0:
        interior.sort(key=pack, reverse=True)
        selected = forced + interior[:rem]
    else:
        selected = forced

    max_id = max(selected)
    rest = [idx for idx in selected if idx != max_id]
    rest.sort(key=pack)
    return rest + [max_id], topk


def _check_case(
    scores: torch.Tensor,
    topk: int,
    *,
    valid: torch.Tensor | None = None,
    num_valid_pages: int | None = None,
    force_begin: int = 0,
    force_end: int = 0,
    out_3d: bool = True,
    with_out_len: bool = True,
    sample_rows: list[int] | None = None,
) -> None:
    rows, blocks = scores.shape
    capacity = blocks if num_valid_pages is None else num_valid_pages
    out = None
    if not out_3d:
        out = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
    out_len = torch.empty((rows,), dtype=torch.int32, device=scores.device) if with_out_len else None

    result = topk_fp16(
        scores,
        topk,
        valid_pages_per_token=valid,
        num_valid_pages=num_valid_pages,
        force_begin_blocks=force_begin,
        force_end_blocks=force_end,
        output=out,
        output_length=out_len,
    )
    if out is not None:
        assert result.data_ptr() == out.data_ptr()
        got = result.cpu()
    else:
        assert result.shape == (1, rows, topk)
        got = result[0].cpu()

    got_len = out_len.cpu().tolist() if out_len is not None else None
    valid_cpu = valid.cpu().tolist() if valid is not None else None
    bits_cpu = scores.view(torch.uint16).cpu()

    check_rows = range(rows) if sample_rows is None else sample_rows
    for r in check_rows:
        raw_v = valid_cpu[r] if valid_cpu is not None else capacity
        nvp = max(0, min(raw_v, capacity, blocks))
        exp_ids, exp_len = _ref_row_topk_fp16(bits_cpu[r].tolist(), topk, nvp, force_begin, force_end)
        assert got[r].tolist() == exp_ids, f"row={r} nvp={nvp} topk={topk} fb={force_begin} fe={force_end}"
        if got_len is not None:
            assert got_len[r] == exp_len


@torch.inference_mode()
def test_topk_fp16_dispatch_tiers():
    device = torch.accelerator.current_accelerator()
    torch.manual_seed(17)

    # Covers identity, short_1warp, regcache (64t/128t), decode_single, sampled (64t/128t),
    # 1warp, medium-capacity fallthrough, MaxTopK == 128 sampled/1warp, and forced_count > 32.
    configs = [
        (8, 32, 32, 0, 0),
        (12, 192, 32, 1, 4),
        (16, 256, 64, 2, 2),
        (200, 640, 64, 1, 4),
        (64, 1016, 128, 4, 4),
        (64, 2048, 32, 1, 2),
        (32, 2560, 128, 2, 6),
        (300, 2048, 128, 20, 20),
        (1100, 2048, 64, 1, 4),
        (32, 8192, 64, 1, 4),
        (16, 16384, 128, 0, 0),
        (16, 8192, 128, 40, 0),
        (320, 4096, 64, 1, 4),
        (300, 4096, 128, 20, 20),
        (640, 4096, 32, 2, 2),
        (1152, 4096, 64, 1, 4),
        (1100, 4096, 128, 20, 20),
    ]
    for idx, (rows, blocks, k, fb, fe) in enumerate(configs):
        scores = torch.randn((rows, blocks), dtype=torch.float16, device=device)
        valid = torch.full((rows,), blocks, dtype=torch.int32, device=device)
        valid[0] = 0
        valid[1] = min(k - 1, blocks)
        valid[2] = min(k, blocks)
        valid[3] = min(k + 1, blocks)
        valid[4] = max(k + 1, blocks // 2)
        sample = sorted({0, 1, 2, 3, 4, rows // 2, rows - 1})
        _check_case(
            scores,
            k,
            valid=valid,
            force_begin=fb,
            force_end=fe,
            out_3d=(idx % 2 == 0),
            sample_rows=sample,
        )


@torch.inference_mode()
def test_topk_fp16_adversarial_and_edges():
    device = torch.accelerator.current_accelerator()

    # Negative zero (-0.0) ranks strictly below positive zero (+0.0); ties break by smaller block ID.
    # Includes 65536 blocks where id=65535 has a zero packed inverse-ID field, plus an all -0.0 row.
    for blocks in (128, 768, 4096, 65536):
        bits = torch.where(
            (torch.arange(blocks, device=device) % 2) == 0,
            torch.tensor(0x8000, dtype=torch.uint16, device=device),
            torch.tensor(0x0000, dtype=torch.uint16, device=device),
        )
        scores = bits.view(torch.float16).unsqueeze(0).repeat(4, 1).contiguous()
        scores[1] = torch.tensor(0x8000, dtype=torch.uint16, device=device).view(torch.float16)
        _check_case(scores, 32, force_begin=1, force_end=2, out_3d=(blocks != 65536))

    # All-equal, heavy ties, monotonic rows, and deterministic unsampled-spike rows that force the
    # two-pass radix fallback across regcache and every sampled dispatch tier (decode_single,
    # sampled-128t, sampled-64t, and 1-warp).
    for rows, blocks, k in (
        (16, 2048, 64),
        (16, 4096, 64),
        (300, 4096, 64),
        (600, 4096, 64),
        (1100, 4096, 32),
    ):
        scores = torch.zeros((rows, blocks), dtype=torch.float16, device=device)
        scores[1] = torch.linspace(-5.0, 5.0, blocks, dtype=torch.float16, device=device)
        scores[2] = torch.linspace(5.0, -5.0, blocks, dtype=torch.float16, device=device)
        scores[3] = (torch.arange(blocks, device=device) % 5).to(torch.float16)
        # For blocks=4096 (force_begin=2), sample group 0 covers [8..71] and group 1 starts >= 136,
        # so indices [2] (lead edge) and [72..135] are never sampled: row 4 exercises fallback with
        # tie-breaking among zeros, while row 5 exercises fallback with distinct positive winners.
        scores[4, 2] = 3.0
        scores[4, 100] = 5.0
        scores[4, 101] = 2.5
        scores[5, 72:136] = torch.linspace(1.0, 4.0, 64, dtype=torch.float16, device=device)
        _check_case(scores, k, force_begin=2, force_end=3, sample_rows=[0, 1, 2, 3, 4, 5, rows - 1])

    # Non-power-of-two topk, num_valid_pages cap, forced == topk, and empty batch.
    torch.manual_seed(99)
    scores = torch.randn((8, 4096), dtype=torch.float16, device=device)
    _check_case(scores, 17, num_valid_pages=1537, force_begin=3, force_end=5)
    _check_case(scores, 16, num_valid_pages=512, force_begin=6, force_end=10)

    empty = torch.empty((0, 1024), dtype=torch.float16, device=device)
    out = topk_fp16(empty, 32)
    assert out.shape == (1, 0, 32)

    # Overflow-safe validation rejects oversized forced window counts without signed wraparound.
    try:
        topk_fp16(scores, 32, force_begin_blocks=(1 << 31) - 1, force_end_blocks=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError for overflowing forced block counts")


@torch.inference_mode()
def test_topk_fp16_nan_and_subnormal_cutoffs():
    device = torch.accelerator.current_accelerator()

    # Case 1: regcache + qNaN (0x7e00) must not overflow kBufCap or leak -2 / stale output.
    s1 = torch.zeros((4, 600), dtype=torch.float16, device=device)
    s1[0, :300] = float("nan")
    s1[1, :550] = float("nan")
    s1[2, :300] = torch.tensor(0xFFFF, dtype=torch.uint16, device=device).view(torch.float16)
    s1[3] = torch.tensor(0xFC00, dtype=torch.uint16, device=device).view(torch.float16)
    s1[3, ::3] = float("nan")
    o1 = torch.full((4, 64), -999, dtype=torch.int32, device=device)
    res1 = topk_fp16(s1, 64, output=o1)
    assert res1.data_ptr() == o1.data_ptr()
    bits1 = s1.view(torch.uint16).cpu()
    got1 = res1.cpu()
    for r in range(4):
        exp_ids, _ = _ref_row_topk_fp16(bits1[r].tolist(), 64, 600, 0, 0)
        assert got1[r].tolist() == exp_ids, f"regcache NaN row={r}"

    # Case 2 & 3: negative NaN (0xffff), positive NaN (0x7ffe/0x7fff at id=0 and forced slots),
    # and mixed NaN / -Inf / -0.0 ties across short_1warp, regcache, decode_single, sampled, 1warp.
    for rows, blocks, k, fb, fe in (
        (6, 128, 8, 0, 0),
        (6, 128, 8, 2, 2),
        (6, 600, 32, 1, 2),
        (6, 4096, 32, 0, 0),
        (6, 4096, 32, 2, 3),
        (300, 4096, 64, 1, 2),
        (1100, 4096, 32, 1, 2),
    ):
        bits = torch.zeros((rows, blocks), dtype=torch.uint16, device=device)
        # Row 0: all negative NaN 0xffff (previously mapped to 0x0000 and overflowed smem_packed).
        bits[0].fill_(0xFFFF)
        # Row 1: fewer than topk finite values + rest 0xffff.
        bits[1].fill_(0xFFFF)
        bits[1, 3 : 3 + max(1, k // 4)] = 0x3C00  # 1.0
        # Row 2: positive NaN 0x7fff at id=0 and 0x7ffe at id=1 (sentinel/latest collision check).
        bits[2, 0] = 0x7FFF
        bits[2, 1] = 0x7FFE
        bits[2, blocks - 1] = 0x7FFF
        # Row 3: mixed -Inf (0xfc00) and NaNs (0x7e00, 0xffff) tying on canonical -Inf key.
        bits[3].fill_(0xFC00)
        bits[3, ::5] = 0x7E00
        bits[3, 1::7] = 0xFFFF
        # Row 4: mixed -0.0 (0x8000) with positive & negative NaNs (exercises Path A max_sample=-0.0).
        bits[4].fill_(0x8000)
        bits[4, 17] = 0x7E00
        bits[4, 99] = 0xFFFF
        # Row 5: NaN majority + scattered finite values.
        bits[5].fill_(0x7E00)
        bits[5, :: max(1, blocks // (k * 2))] = 0x3800  # 0.5
        _check_case(
            bits.view(torch.float16),
            k,
            force_begin=fb,
            force_end=fe,
            sample_rows=[0, 1, 2, 3, 4, 5, rows - 1],
        )

    # Directed FP16 subnormal & mixed -0.0/+0.0 cutoff tests across regcache and sampled tiers.
    for rows, blocks, k in (
        (4, 600, 64),
        (200, 640, 64),
        (16, 2048, 64),
        (16, 4096, 64),
        (320, 4096, 64),
        (600, 4096, 64),
        (1100, 4096, 32),
    ):
        bits = torch.full((rows, blocks), 0x8004, dtype=torch.uint16, device=device)
        # Row 0: positive subnormals (0x0003, 0x0002, 0x0001) at the cutoff above +0.0 / -0.0.
        bits[0] = torch.where(
            (torch.arange(blocks, device=device) % 2) == 0,
            torch.tensor(0x0000, dtype=torch.uint16, device=device),
            torch.tensor(0x8000, dtype=torch.uint16, device=device),
        )
        stride0 = max(1, blocks // (k * 2))
        bits[0, 5 : 5 + (k // 2) * stride0 : stride0] = 0x0002
        bits[0, 7 : 7 + (k // 2 + 12) * stride0 : stride0] = 0x0001
        # Row 1: negative subnormals (0x8001, 0x8002, 0x8003) at the cutoff below -0.0.
        bits[1].fill_(0x8003)
        bits[1, 3 : 3 + (k // 2) * stride0 : stride0] = 0x8000  # -0.0
        bits[1, 9 : 9 + (k // 2 + 12) * stride0 : stride0] = 0x8001  # -min_subnormal
        bits[1, 11 : 11 + k * stride0 : stride0] = 0x8002
        # Row 2: mixed -0.0 / +0.0 cutoff where threshold lands on -0.0 (0x8000).
        bits[2].fill_(0x8000)
        bits[2, 13 : 13 + (k - 6) * stride0 : stride0] = 0x0000  # +0.0
        bits[2, ::11] = 0x8001  # -min_subnormal
        # Row 3: dense cycle through negative subnormals, -0.0, +0.0, and positive subnormals.
        palette = torch.tensor(
            [0x8008, 0x8004, 0x8002, 0x8001, 0x8000, 0x0000, 0x0001, 0x0002, 0x0004],
            dtype=torch.int32,
            device=device,
        )
        bits[3] = palette[torch.arange(blocks, device=device) % len(palette)].to(torch.uint16)
        _check_case(
            bits.view(torch.float16),
            k,
            force_begin=1,
            force_end=2,
            sample_rows=[0, 1, 2, 3, rows - 1],
        )


@torch.inference_mode()
def test_topk_fp16_validation_before_allocation():
    device = torch.accelerator.current_accelerator()
    scores = torch.zeros((4, 128), dtype=torch.float16, device=device)

    for kwargs in (
        {"topk": 0},
        {"topk": 129},
        {"topk": 32, "force_begin_blocks": -1},
        {"topk": 32, "force_end_blocks": -1},
        {"topk": 32, "num_valid_pages": -1},
        {"topk": 32, "num_valid_pages": 129},
        {"topk": 32, "valid_pages_per_token": torch.zeros((3,), dtype=torch.int32, device=device)},
        {"topk": 32, "output_length": torch.zeros((3,), dtype=torch.int32, device=device)},
    ):
        k = kwargs.pop("topk")
        try:
            topk_fp16(scores, k, **kwargs)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"Expected RuntimeError for invalid args k={k}, kwargs={kwargs}")

    # Case 4: invalid rows (> INT32_MAX) with output=None must raise RuntimeError before allocating output.
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes >= 6 * (1024 ** 3):
        bad = torch.empty((2_200_000_000, 1), dtype=torch.float16, device=device)
        try:
            topk_fp16(bad, 128, force_begin_blocks=-1)
        except RuntimeError as exc:
            assert not isinstance(exc, torch.OutOfMemoryError)
        else:
            raise AssertionError("Expected RuntimeError for rows > INT32_MAX before output allocation")
        del bad


@torch.inference_mode()
def test_topk_fp16_cuda_graph():
    device = torch.accelerator.current_accelerator()
    torch.manual_seed(7)
    rows, blocks, k = 32, 4096, 64
    scores = torch.randn((rows, blocks), dtype=torch.float16, device=device)
    valid = torch.full((rows,), blocks, dtype=torch.int32, device=device)
    out = torch.empty((1, rows, k), dtype=torch.int32, device=device)
    out_len = torch.empty((1, rows), dtype=torch.int32, device=device)

    # Warmup before capture.
    topk_fp16(
        scores, k, valid_pages_per_token=valid, force_begin_blocks=1, force_end_blocks=4,
        output=out, output_length=out_len,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        topk_fp16(
            scores, k, valid_pages_per_token=valid, force_begin_blocks=1, force_end_blocks=4,
            output=out, output_length=out_len,
        )

    scores.copy_(torch.randn((rows, blocks), dtype=torch.float16, device=device))
    valid[0] = 20
    valid[1] = 2048
    graph.replay()
    torch.cuda.synchronize()

    bits_cpu = scores.view(torch.uint16).cpu()
    got = out[0].cpu()
    got_len = out_len[0].cpu().tolist()
    for r in (0, 1, rows - 1):
        exp_ids, exp_len = _ref_row_topk_fp16(bits_cpu[r].tolist(), k, int(valid[r].item()), 1, 4)
        assert got[r].tolist() == exp_ids
        assert got_len[r] == exp_len


if __name__ == "__main__":
    test_topk_fp16_dispatch_tiers()
    test_topk_fp16_adversarial_and_edges()
    test_topk_fp16_nan_and_subnormal_cutoffs()
    test_topk_fp16_validation_before_allocation()
    test_topk_fp16_cuda_graph()
    print("Passed FP16 TopK tests.")
