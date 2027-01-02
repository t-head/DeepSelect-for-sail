"""OOM fallback, API contract, overlap, layout, and adversarial edge-case tests."""

from pathlib import Path
import sys

import pytest
import torch

import deep_select
from lib import (
    TestParam,
    Testcase,
    aligned_scores_empty,
    assert_readonly,
    call_topk,
    check_decode_result,
    check_readonly,
    check_result,
    check_workspace_oom,
    current_device,
    generate_testcase,
    make_length_case,
    make_param,
    resolve_batch,
    snapshot_readonly,
)

FP32_MODES = [
    pytest.param("fast", id="fp32_fast"),
    pytest.param("increase", id="fp32_increase"),
]
_IDX_DTYPES = {"int32": torch.int32, "int64": torch.int64}
_SCORE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


@pytest.fixture(scope="module", autouse=True)
def _default_accelerator_device():
    torch.set_default_device(current_device())
    try:
        yield
    finally:
        torch.set_default_device(None)


# ---------------------------------------------------------------------------
# 1. Workspace OOM fallback tests
# ---------------------------------------------------------------------------

@pytest.mark.oom
@pytest.mark.parametrize(
    ("dtype", "mode", "batch", "width", "k", "variant", "end", "offset"),
    [
        pytest.param(torch.bfloat16, "fast", ("coop", 0), 524288, 1024, 0, True, False, id="bf16_coop"),
        pytest.param(torch.float32, "fast", 4, 131072, 2048, 4, False, True, id="fp32_fast_sampler_bucket"),
        pytest.param(torch.float32, "increase", 4, 131072, 2048, 4, False, True, id="fp32_increase_sampler_bucket"),
        pytest.param(torch.float32, "fast", 2, 524288, 2048, 0, True, True, id="fp32_fast_indexer_coop"),
        pytest.param(torch.float32, "increase", 2, 524288, 2048, 0, True, True, id="fp32_increase_indexer_coop"),
    ],
)
@torch.inference_mode()
def test_workspace_oom_fallback(dtype, mode, batch, width, k, variant, end, offset) -> None:
    p = make_param(batch, width, k, dtype=dtype, mode=mode, variant=variant, end=end, offset=offset, seed=900000 + width + k)
    t = generate_testcase(p)
    if t.end is not None:
        t.end[-1] = p.vocab_size
    snaps = snapshot_readonly((("input", t.input), ("end", t.end), ("offset", t.output_idx_offset)))
    out_idx = torch.empty((p.batch_size, p.topk), dtype=p.out_idx_dtype, device=t.input.device)
    out_val = torch.empty((p.batch_size, p.topk), dtype=p.dtype, device=t.input.device) if p.return_value else None
    label = f"{'FP32' if dtype == torch.float32 else 'BF16'}({mode})"
    check_workspace_oom(
        lambda: call_topk(p, t, out_idx, out_val),
        out_idx,
        lambda res: (check_readonly(snaps), check_result(p, t, res)),
        label=label,
        extra_outputs=(out_val,) if out_val is not None else (),
    )


# ---------------------------------------------------------------------------
# 2. Preallocated reuse, API guards, and input/output overlap staging
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("dtype", "mode"),
    [
        pytest.param(torch.bfloat16, "fast", id="bf16_fast"),
        pytest.param(torch.float32, "fast", id="fp32_fast"),
        pytest.param(torch.float32, "increase", id="fp32_increase"),
    ],
)
@pytest.mark.parametrize("variant", [5, 7], ids=["int32", "int64"])
@torch.inference_mode()
def test_preallocated_output_reuse_and_padding(dtype, mode, variant) -> None:
    p = make_param(5, 1025, 512, dtype=dtype, mode=mode, variant=variant, end=True, offset=True, seed=901000 + variant)
    t = make_length_case(p)
    increasing = (torch.arange(p.vocab_size, dtype=torch.int32) + 0x3F00).to(torch.int16).view(torch.bfloat16)
    t.input.copy_(increasing.unsqueeze(0))
    check_result(p, t, call_topk(p, t))

    output_idx = torch.full((p.batch_size, p.topk), -777, dtype=p.out_idx_dtype)
    columns = torch.arange(p.topk, dtype=torch.int64).unsqueeze(0)
    for reverse, return_value in ((False, True), (True, False)):
        if reverse:
            t.input.copy_(increasing.flip(0).unsqueeze(0))
            t.end = t.end.flip(0)
            t.output_idx_offset = -t.output_idx_offset
        values, indices = deep_select.topk(
            t.input, p.topk, sorted=False, end=t.end, indices_type=p.out_idx_dtype, sorted_index=True,
            output_idx=output_idx, output_idx_offset=t.output_idx_offset,
            idx_oob_fill_value=p.idx_oob_fill_value, value_oob_fill_value=p.value_oob_fill_value,
            return_value=return_value, abort_when_nan_found=False, mode=p.mode,
        )
        assert indices.data_ptr() == output_idx.data_ptr() and indices.dtype == p.out_idx_dtype
        valid = columns < t.end.clamp(max=p.topk).unsqueeze(1)
        starts = torch.zeros_like(t.end) if reverse else (t.end - p.topk).clamp(min=0)
        src = columns + starts.unsqueeze(1)
        expected_idx = torch.where(valid, src + t.output_idx_offset.unsqueeze(1), p.idx_oob_fill_value).to(p.out_idx_dtype)
        assert torch.equal(indices[~valid], torch.full_like(indices[~valid], p.idx_oob_fill_value))
        assert torch.equal(indices, expected_idx) and torch.equal(output_idx, expected_idx)
        if return_value:
            expected_val = t.input.gather(1, torch.where(valid, src, 0)).masked_fill(~valid, p.value_oob_fill_value)
            assert values is not None and values.dtype == p.dtype and torch.equal(values, expected_val)
        else:
            assert values is None


@pytest.mark.parametrize("bad_mode", ["steady", "unknown", 1, None])
@torch.inference_mode()
def test_api_invalid_mode_rejected(bad_mode) -> None:
    ones = torch.ones((1, 1024), dtype=torch.float32)
    seq = torch.full((1,), 1024, dtype=torch.int32)
    pages = torch.arange(16, dtype=torch.int32).view(1, -1)
    with pytest.raises(ValueError):
        deep_select.topk(ones, 512, mode=bad_mode)
    with pytest.raises(ValueError):
        deep_select.topk_decode(ones, seq, 512, mode=bad_mode)
    with pytest.raises(ValueError):
        deep_select.topk_page_transform(ones.bfloat16(), 512, page_table=pages, page_size=64, end=seq, mode=bad_mode)


@pytest.mark.parametrize("dtype_name", ["bf16", "fp16"])
@torch.inference_mode()
def test_api_increase_rejected_on_low_precision(dtype_name) -> None:
    scores = torch.ones((1, 1024), dtype=_SCORE_DTYPES[dtype_name])
    seq = torch.full((1,), 1024, dtype=torch.int32)
    with pytest.raises(ValueError):
        deep_select.topk(scores, 512, mode="increase")
    with pytest.raises(ValueError):
        deep_select.topk_decode(scores, seq, 512, mode="increase")
    if dtype_name == "bf16":
        pages = torch.arange(16, dtype=torch.int32).view(1, -1)
        with pytest.raises(ValueError):
            deep_select.topk_page_transform(scores, 512, page_table=pages, page_size=64, end=seq, mode="increase")


@pytest.mark.parametrize("bad_int", [-1, 2, 3, 8])
@torch.inference_mode()
def test_api_native_invalid_mode_rejected(bad_int) -> None:
    from deep_select import deep_select_ppu as native

    ones = torch.ones((1, 1024), dtype=torch.float32)
    bf = ones.bfloat16()
    seq = torch.full((1,), 1024, dtype=torch.int32)
    out = torch.empty((1, 512), dtype=torch.int32)
    with pytest.raises(RuntimeError):
        native.topk(ones, 512, None, seq, False, False, None, out, None, -1, -torch.inf, False, False, bad_int)
    with pytest.raises(RuntimeError):
        native.topk_decode(ones, seq, 512, 1, out, -1, False, bad_int)
    if bad_int == 2:
        with pytest.raises(RuntimeError):
            native.topk(bf, 512, None, seq, False, False, None, out, None, -1, -torch.inf, False, False, 1)
        with pytest.raises(RuntimeError):
            native.topk_decode(bf, seq, 512, 1, out, -1, False, 1)
        with pytest.raises(RuntimeError):
            native.topk_page_transform(bf, 512, out, 64, seq, False, out, -1, False, 1)


@pytest.mark.parametrize("mode", FP32_MODES)
@torch.inference_mode()
def test_api_param_guards_and_empty_batch(mode) -> None:
    ones = torch.ones((1, 1024), dtype=torch.float32)
    seq = torch.full((1,), 1024, dtype=torch.int32)
    with pytest.raises(ValueError):
        deep_select.topk(ones, 512, begin=seq, mode=mode)
    with pytest.raises(ValueError):
        deep_select.topk(ones, 512, hint=seq, mode=mode)
    with pytest.raises(ValueError):
        deep_select.topk(ones, 512, return_value=False, output_val=ones[:, :512], mode=mode)
    with pytest.raises(RuntimeError):
        deep_select.topk(ones, 512, sorted=True, sorted_index=True, mode=mode)
    with pytest.raises(RuntimeError):
        deep_select.topk(ones, 512, sorted=True, return_value=False, mode=mode)
    for bad_k in (0, 4097):
        with pytest.raises(RuntimeError):
            deep_select.topk(ones, bad_k, mode=mode)
    overlap_rows_out = torch.empty((512,), dtype=torch.int32).as_strided((2, 512), (0, 1))
    with pytest.raises(RuntimeError):
        deep_select.topk(torch.ones((2, 1024)), 512, indices_type=torch.int32, return_value=False, output_idx=overlap_rows_out, mode=mode)

    for bad_k in (511, 4096):
        with pytest.raises(ValueError):
            deep_select.topk_decode(ones, seq, bad_k, mode=mode)
    with pytest.raises(ValueError):
        deep_select.topk_decode(ones.bfloat16(), seq, 512)
    with pytest.raises(ValueError):
        deep_select.topk_decode(ones, seq, torch.tensor(512, device=ones.device), mode=mode)
    with pytest.raises(ValueError):
        deep_select.topk_decode(ones, seq, 512, torch.tensor(1, device=ones.device), mode=mode)

    empty_x = torch.empty((0, 1024), dtype=torch.float32)
    ev, ei = deep_select.topk(empty_x, 512, indices_type=torch.int32, return_value=True, mode=mode)
    assert ev.shape == (0, 512) and ei.shape == (0, 512)
    ed = deep_select.topk_decode(empty_x, torch.empty((0,), dtype=torch.int32), 512, 2, mode=mode)
    assert ed.shape == (0, 512) and ed.dtype == torch.int32


@pytest.mark.parametrize("mode", FP32_MODES)
@torch.inference_mode()
def test_api_output_disjoint_and_fp32_overlap_staging(mode) -> None:
    buf = torch.empty((2, 2048), dtype=torch.float32)
    val, idx = buf[:, :512], buf[:, 1024:].view(torch.int32)[:, :512]
    v, i = deep_select.topk(torch.ones((2, 1024)), 512, indices_type=torch.int32, output_idx=idx, output_val=val, mode=mode)
    assert v.data_ptr() == val.data_ptr() and i.data_ptr() == idx.data_ptr()
    with pytest.raises(RuntimeError):
        deep_select.topk(torch.ones((2, 1024)), 512, indices_type=torch.int32, output_idx=idx, output_val=idx.view(torch.float32)[:, :512], mode=mode)
    bf = torch.ones((1, 1024), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        deep_select.topk(bf, 512, output_val=bf[:, :512])

    for rv in (False, True):
        obuf = torch.randn((4, 4096), dtype=torch.float32)
        oend = torch.tensor([0, 511, 512, 4096], dtype=torch.int32)
        snap = Testcase(obuf.clone(), oend.clone(), None)
        oidx = obuf[:, :512].view(torch.int32)
        oval = obuf[:, 512:1024] if rv else None
        op = TestParam(4, 4096, 512, 0, return_value=rv, dtype=torch.float32, out_idx_dtype=torch.int32, enable_end_position=True, mode=mode)
        ores = call_topk(op, Testcase(obuf, oend, None), output_idx=oidx, output_val=oval)
        assert ores[1].data_ptr() == oidx.data_ptr() and (not rv or ores[0].data_ptr() == oval.data_ptr())
        check_result(op, snap, ores)

    end_out = torch.empty((4, 512), dtype=torch.int32)
    end_vec = end_out[0, :4]
    end_vec.copy_(torch.tensor([0, 511, 512, 2048], dtype=torch.int32))
    end_in = torch.randn((4, 2048), dtype=torch.float32)
    end_snap = Testcase(end_in.clone(), end_vec.clone(), None)
    end_p = TestParam(4, 2048, 512, 0, return_value=False, dtype=torch.float32, out_idx_dtype=torch.int32, enable_end_position=True, mode=mode)
    check_result(end_p, end_snap, call_topk(end_p, Testcase(end_in, end_vec, None), output_idx=end_out))

    nan_buf = torch.randn((2, 4096), dtype=torch.float32)
    nan_buf[0, 123] = torch.nan
    nan_snap = Testcase(nan_buf.clone(), None, None)
    nan_idx = nan_buf[:, :512].view(torch.int32)
    nan_tail = nan_idx[0, 1:].clone()
    nan_p = TestParam(2, 4096, 512, 0, return_value=False, dtype=torch.float32, out_idx_dtype=torch.int32, mode=mode)
    nan_res = call_topk(nan_p, Testcase(nan_buf, None, None), output_idx=nan_idx)
    assert nan_idx[0, 0].item() == 0x3F3F3F3F and torch.equal(nan_idx[0, 1:], nan_tail)
    check_result(nan_p, nan_snap, nan_res)


# ---------------------------------------------------------------------------
# 3. Layout, boundary, and adversarial regression tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize("sorted_value", [False, True])
@torch.inference_mode()
def test_edge_signed_zero_and_subnormal_cutoff(mode, sorted_value) -> None:
    scores = torch.full((1, 1024), -1.0, dtype=torch.float32)
    scores[0, :6] = torch.tensor([-0.0, 0.0, 1.0, 1.0, 0.0, 1.0e-45], dtype=torch.float32)
    p = TestParam(1, 1024, 5, 0, return_value=True, dtype=torch.float32, out_idx_dtype=torch.int64, sorted_value=sorted_value, mode=mode)
    data = Testcase(scores, None, None)
    with assert_readonly(input=scores):
        v, i = call_topk(p, data)
    check_result(p, data, (v, i))
    if mode == "increase":
        expected = [2, 3, 5, 0, 1] if sorted_value else [0, 1, 2, 3, 5]
        assert i.tolist() == [expected]


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(("k", "rv", "with_end"), [(512, False, True), (128, True, False)])
@torch.inference_mode()
def test_edge_unaligned_base_address(mode, k, rv, with_end) -> None:
    scores = torch.randn((4, 8192 + 256), dtype=torch.float32)[:, 1:1 + 8192]
    assert scores.data_ptr() % 16 != 0 and scores.stride(0) % 256 == 0
    end = torch.tensor([0, 512, 4097, 8192], dtype=torch.int32) if with_end else None
    p = TestParam(4, 8192, k, 0, return_value=rv, dtype=torch.float32, out_idx_dtype=torch.int32, enable_end_position=with_end, mode=mode)
    data = Testcase(scores, end, None)
    with assert_readonly(input=scores, end=end):
        res = call_topk(p, data)
    check_result(p, data, res)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize("batch", [8, 160])
@torch.inference_mode()
def test_edge_unaligned_stride_k512(mode, batch) -> None:
    scores = torch.randn((batch, 4100), dtype=torch.float32)
    assert scores.stride(0) == 4100 and scores.stride(0) % 256 != 0
    end = torch.randint(0, 4101, (batch,), dtype=torch.int32)
    end[0], end[1], end[2] = 0, 512, 4100
    p = TestParam(batch, 4100, 512, 0, return_value=False, dtype=torch.float32, out_idx_dtype=torch.int32, enable_end_position=True, mode=mode)
    data = Testcase(scores, end, None)
    with assert_readonly(input=scores, end=end):
        res = call_topk(p, data)
    check_result(p, data, res)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(
    ("batch", "n", "k", "rv"),
    [
        (2, 4096, 512, False),
        (4, 22784, 2048, False),
        (("sm", 4), 49152, 2048, False),
        (("sm", 2), 131072, 2048, False),
        (2, 524288, 2048, False),
        (8, 131072, 2048, True),
    ],
)
@torch.inference_mode()
def test_edge_signed_end_clamp(mode, batch, n, k, rv) -> None:
    b = resolve_batch(batch)
    ramp = torch.arange(n, dtype=torch.float32).repeat(b, 1)
    end = torch.tensor([-2147483648, 2147483647], dtype=torch.int32).repeat(b // 2)
    p = TestParam(b, n, k, 0, return_value=rv, dtype=torch.float32, out_idx_dtype=torch.int32,
                  enable_end_position=True, idx_oob_fill_value=-1, value_oob_fill_value=float("-inf"), mode=mode)
    data = Testcase(ramp, end, None)
    with assert_readonly(input=ramp, end=end):
        res = call_topk(p, data)
    check_result(p, data, res)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(("batch", "n", "k", "rv"), [(4, 8192, 512, False), (("sm", 4), 49152, 2048, False), (2, 524288, 2048, False), (4, 16384, 512, True)])
@torch.inference_mode()
def test_edge_oob_nan_ignored(mode, batch, n, k, rv) -> None:
    b = resolve_batch(batch)
    scores = torch.randn((b, n), dtype=torch.float32)
    end = torch.full((b,), n - 37, dtype=torch.int32)
    end[0], end[1] = min(k - 1, n - 1), k
    scores.masked_fill_(torch.arange(n, device=scores.device).unsqueeze(0) >= end.unsqueeze(1), torch.nan)
    p = TestParam(b, n, k, 0, return_value=rv, dtype=torch.float32, out_idx_dtype=torch.int32, enable_end_position=True, mode=mode)
    check_result(p, Testcase(scores, end, None), call_topk(p, Testcase(scores, end, None)))


@pytest.mark.parametrize("mode", FP32_MODES)
@torch.inference_mode()
def test_edge_split_recovery_coherency(mode) -> None:
    b, n, k = 3, 1048576, 2048
    scores = torch.full((b, n), -10.0, dtype=torch.float32)
    scores[0].fill_(1.0)
    scores[0, torch.arange(32, dtype=torch.int64) * 32768 + 7] = 100.0
    stripe_cols = torch.arange(26, dtype=torch.int64) * 40000 + 500
    scores[1, stripe_cols] = 150.0
    scores[1, 2048:5048] = 10.0 + torch.arange(3000, dtype=torch.float32) * 1e-5
    scores[2, stripe_cols] = 150.0
    scores[2, 2048:8048] = 10.0 + torch.arange(6000, dtype=torch.float32) * 1e-5
    for seg in (0, 200, 400, 600, 800):
        start = (seg * 1024 + (((((seg * 2654435761) >> 16) & 0xFFFF) * 1008) >> 16)) & ~3
        scores[1:, start:start + 16] = 200.0

    off = torch.tensor([17, -13, 29], dtype=torch.int32)
    p = TestParam(b, n, k, 0, return_value=False, dtype=torch.float32, out_idx_dtype=torch.int32, enable_output_idx_offset=True, mode=mode)
    data = Testcase(scores, None, off)
    out = torch.empty((b, k), dtype=torch.int32)
    for poison in (0x7777777, n - 1):
        out.fill_(poison)
        with assert_readonly(input=scores, offset=off):
            res = call_topk(p, data, output_idx=out)
        assert res[1].data_ptr() == out.data_ptr()
        check_result(p, data, res)

    dev_mod = torch.get_device_module(current_device())
    stream = dev_mod.Stream()
    with assert_readonly(input=scores, offset=off):
        with dev_mod.stream(stream):
            graph = dev_mod.CUDAGraph()
            with dev_mod.graph(graph, stream=stream):
                call_topk(p, data, output_idx=out)
            out.fill_(0x5555555)
            graph.replay()
        stream.synchronize()
    check_result(p, data, (None, out))


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(("n", "k", "use_end", "idx_dtype"), [
    (32768, 512, False, "int32"), (65536, 512, True, "int32"), (131072, 2048, False, "int32"),
    (262144, 2048, True, "int32"), (32768, 512, False, "int64"),
])
@torch.inference_mode()
def test_edge_stride0_topk(mode, n, k, use_end, idx_dtype) -> None:
    out_dtype = _IDX_DTYPES[idx_dtype]
    scores = torch.linspace(-1.0, 1.0, n, dtype=torch.float32).flip(0).view(1, n).contiguous()
    scores[0, 100:100 + k // 2] = 5.0
    scores[0, n - k:n - k // 4] = 5.0
    scores[0, n - 32:] = 10.0
    end = torch.tensor([n - 7], dtype=torch.int32) if use_end else None
    out = torch.full((k,), -999, dtype=out_dtype).as_strided((1, k), (0, 1))
    assert out.stride(0) == 0
    p = TestParam(1, n, k, 0, return_value=False, dtype=torch.float32, out_idx_dtype=out_dtype, enable_end_position=use_end, mode=mode)
    with assert_readonly(input=scores, end=end):
        res = call_topk(p, Testcase(scores, end, None), output_idx=out)
    assert res[1].data_ptr() == out.data_ptr()
    check_result(p, Testcase(scores, end, None), res)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(("n", "k"), [(32768, 512), (131072, 2048), (524288, 2048)])
@torch.inference_mode()
def test_edge_stride0_decode(mode, n, k) -> None:
    scores = torch.linspace(-1.0, 1.0, n, dtype=torch.float32).flip(0).view(1, n).contiguous()
    scores[0, 50:50 + k] = 4.0
    scores[0, n - 64:] = 9.0
    seq = torch.tensor([n - 3], dtype=torch.int32)
    out = torch.full((k,), -999, dtype=torch.int32).as_strided((1, k), (0, 1))
    assert out.stride(0) == 0
    with assert_readonly(logits=scores, seq_lens=seq):
        deep_select.topk_decode(scores, seq, k, 1, mode=mode, output_idx=out)
    check_decode_result(scores, seq, k, 1, out, idx_oob_fill_value=-1, mode=mode)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize("k", [513, 528, 548])
@pytest.mark.parametrize("n", [32768, 163840])
@pytest.mark.parametrize(("b", "use_end"), [(1, False), (4, True)])
@torch.inference_mode()
def test_edge_smallk_1pass_boundary(mode, k, n, b, use_end) -> None:
    scores = torch.randn((b, n), dtype=torch.float32)
    scores[:, ::97] = 3.5
    end = torch.full((b,), n - 5, dtype=torch.int32) if use_end else None
    p = TestParam(b, n, k, 0, return_value=False, dtype=torch.float32, out_idx_dtype=torch.int32, enable_end_position=use_end, mode=mode)
    data = Testcase(scores, end, None)
    with assert_readonly(input=scores, end=end):
        res = call_topk(p, data)
    check_result(p, data, res)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize("n", [8193, 8320, 8448])
@torch.inference_mode()
def test_edge_single_tail_geometry(mode, n) -> None:
    scores = aligned_scores_empty(4, n, torch.float32)
    scores.fill_(-1.0)
    scores[:, 8192:n] = 10.0
    scores[:, :600] = 2.0
    end = torch.tensor([8192, n, n, min(n, 8257)], dtype=torch.int32)
    p = TestParam(4, n, 512, 0, return_value=False, dtype=torch.float32, out_idx_dtype=torch.int32, enable_end_position=True, mode=mode)
    data = Testcase(scores, end, None)
    with assert_readonly(input=scores, end=end):
        res = call_topk(p, data)
    check_result(p, data, res)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(("n", "k", "idx_dtype"), [
    (65536, 2048, "int32"), (131072, 2048, "int32"), (131072, 2048, "int64"),
    (131072, 4096, "int32"), (262144, 2048, "int32"), (262144, 4096, "int64"),
])
@torch.inference_mode()
def test_edge_sampler_bucket_ties_and_retry(mode, n, k, idx_dtype) -> None:
    out_dtype = _IDX_DTYPES[idx_dtype]
    bx = torch.empty((4, n), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(91000 + n + k)
    bx[0] = torch.randn(n, generator=gen, device="cpu").to(bx.device)
    bx[0, 0::1024] = -0.0
    bx[0, 512::1024] = 0.0
    bx[1] = torch.randint(-8, 9, (n,), generator=gen, device="cpu").float().to(bx.device)
    bx[2].fill_(-1.0)
    bx[2, 17:17 + k // 2] = 10.0
    bx[2, n - 3500:n] = 1.0
    bx[3].fill_(-10.0)
    cluster = min(n - 1024, max(20000, 5 * k))
    bx[3, n - cluster:] = torch.linspace(5.0, 15.0, cluster, dtype=torch.float32, device=bx.device)

    off = torch.tensor([0, 31, -19, 1024], dtype=torch.int32)
    p = TestParam(4, n, k, 0, return_value=True, sorted_value=False, sorted_index=False,
                  dtype=torch.float32, out_idx_dtype=out_dtype, enable_output_idx_offset=True, mode=mode)
    bidx = torch.full((4, k), -777, dtype=out_dtype)
    bval = torch.full((4, k), -33.0, dtype=torch.float32)
    with assert_readonly(input=bx, offset=off):
        res = call_topk(p, Testcase(bx, None, off), output_idx=bidx, output_val=bval)
    assert res[0].data_ptr() == bval.data_ptr() and res[1].data_ptr() == bidx.data_ptr()
    check_result(p, Testcase(bx, None, off), res)


@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize("k", [512, 1024, 2048, 4096])
@torch.inference_mode()
def test_edge_public_wide_traversal(mode, k) -> None:
    wide = torch.arange(384000, dtype=torch.float32).repeat(16, 1)
    wide[1::2].neg_()
    ends = torch.tensor([384000, 383999, 32769, 8193, 4097, 4096, 383997, 383998], dtype=torch.int32).repeat_interleave(2)
    p = TestParam(16, wide.size(1), k, 0, dtype=torch.float32, return_value=True, enable_end_position=True, mode=mode)
    check_result(p, Testcase(wide, ends, None), call_topk(p, Testcase(wide, ends, None)))


@pytest.mark.parametrize("mode", FP32_MODES)
@torch.inference_mode()
def test_edge_decode_nan_and_short_rows(mode) -> None:
    scores = torch.zeros((6, 8192), dtype=torch.float32)
    scores[:, :100] = 2.0
    scores[:, 600:1200] = 1.0
    scores[0, 0] = scores[1, 10] = scores[2, 0] = scores[4, 8191] = torch.nan
    seq = torch.tensor([300, 8192, 8191], dtype=torch.int32)
    out = torch.full((6, 512), 77, dtype=torch.int32)
    with assert_readonly(logits=scores, seq_lens=seq):
        deep_select.topk_decode(scores, seq, 512, 2, mode=mode, output_idx=out, idx_oob_fill_value=-9)
    check_decode_result(scores, seq, 512, 2, out, idx_oob_fill_value=-9, mode=mode)


if __name__ == "__main__":
    sys.exit(int(pytest.main([
        str(Path(__file__).resolve()), "-p", "no:cacheprovider",
        "-o", "markers=oom", *sys.argv[1:],
    ])))
