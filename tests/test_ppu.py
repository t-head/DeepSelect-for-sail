import argparse
from dataclasses import dataclass
import sys
import traceback

import torch

import deep_select
from lib import (
    TestParam, Testcase, call_topk, check_decode_result, check_result,
    check_workspace_oom, generate_testcase,
)


@dataclass
class Case:
    name: str
    param: TestParam
    kind: str = "generated"
    quick: bool = False


def build_cases(quick=False, dtype=torch.bfloat16, mode="fast"):
    cases = []

    def add(label, batch, width, k, variant=0, distribution="normal",
            end=False, offset=False, kind="generated", quick=False,
            sorted_value=False):
        p = TestParam(
            batch_size=batch,
            vocab_size=width,
            topk=k,
            sorted_index=bool(variant & 1),
            return_value=bool(variant & 4),
            dtype=dtype,
            out_idx_dtype=torch.int64 if variant & 2 else torch.int32,
            enable_end_position=end,
            enable_output_idx_offset=offset,
            distribution=distribution,
            idx_oob_fill_value=-2000003,
            value_oob_fill_value=-17.0,
            seed=890000 + len(cases),
            sorted_value=sorted_value,
            mode=mode,
        )
        name = (
            f"{label}/b{batch}/n{width}/k{k}"
            f"/i{p.out_idx_dtype.itemsize * 8}"
            f"/si{int(p.sorted_index)}/rv{int(p.return_value)}"
            f"/end{int(end)}/off{int(offset)}"
        ) + ("/sv1" if sorted_value else "") + (f"/m_{mode}" if mode != "fast" else "")
        cases.append(Case(name, p, kind, quick))
        # As upstream, FP32 also covers value-sorted output wherever values are returned without index sorting.
        if dtype == torch.float32 and p.return_value and not p.sorted_index and not sorted_value:
            add(label, batch, width, k, variant, distribution, end, offset, kind, quick, sorted_value=True)

    ks = (1, 512, 1024, 1231, 2048, 4096)
    for ki, k in enumerate(ks):
        shapes = (
            ("short-or-equal", max(1, k - 1)),
            ("k-plus-one", k + 1),
            ("init-tail", 8193),
            ("init-limit", 16384),
            ("main-tail", 16385),
            ("main-64k", 65536),
            ("ring-wrap", 65537),
            ("ring-wrap-long", 131585),
        )
        for si, (label, width) in enumerate(shapes):
            add(label, 3, width, k, variant=(ki + si) % 8,
                offset=bool((ki + si) & 1),
                quick=label in ("short-or-equal", "main-tail"))

    for ki, k in enumerate(ks):
        distributions = ("zeros", "positive-subnormals", "negative-subnormals",
                         "signed-zeros-infs", "positive-nan", "negative-nan")
        for di, label in enumerate(distributions):
            width = 8193 if (ki + di) % 2 == 0 else 16385
            add(label, 3, width, k, variant=(ki + di) % 8,
                distribution=label, offset=bool((ki + di) & 1),
                quick=k == 512)

    add("short-nan", 3, 511, 512, distribution="negative-nan", quick=True)

    for width in (8193, 16385):
        for variant in range(8):
            add("output-options", 3, width, 1024, variant=variant,
                end=variant % 3 == 0, offset=True)

    for batch in (1, 6):
        for k in (512, 1024):
            add("small-batch-long-row", batch, 524288, k,
                variant=7 if batch == 1 else 0, offset=batch == 1)

    for k in (512, 4096):
        add("maximum-width", 1, (1 << 23) - 1, k, variant=7)

    for k in (512, 1024):
        for width in (8193, 16385):
            add("occ2", 257, width, k,
                variant=7 if width == 8193 else 0, offset=width == 8193)

    for batch, width in ((273, 1025), (274, 2048), (273, 2049), (274, 3071), (274, 3073)):
        for distribution in ("normal", "signed-zeros-infs", "positive-subnormals", "negative-nan"):
            add("ragged-short", batch, width, 512, distribution=distribution,
                end=True, offset=True, quick=distribution == "normal")

    for batch, width, distribution in ((6, 32767, "normal"), (16, 65536, "negative-nan"),
                                       (17, 65537, "signed-zeros-infs"), (128, 131071, "negative-subnormals")):
        add("ragged-wide", batch, width, 512, distribution=distribution, end=True, offset=True)

    for width, distribution in ((65536, "normal"), (19137, "zeros")):
        add("ragged-persistent", 1025, width, 512, distribution=distribution, end=True, offset=True)

    for ki, k in enumerate(ks):
        add("explicit-lengths-offsets", 5, 16385, k, variant=4 | (ki % 4),
            end=True, offset=True, kind="lengths", quick=k == 1231)

    for variant in (5, 7):
        add("preallocated-reuse-padding", 5, 1025, 512, variant=variant,
            end=True, offset=True, kind="reuse", quick=True)

    for batch, width, distribution in ((2047, 4097, "normal"), (2048, 4097, "normal"),
                                       (2049, 8192, "negative-nan"), (1, 65537, "normal"),
                                       (16, 131072, "signed-zeros-infs")):
        add("ragged-dispatch-boundary", batch, width, 512, distribution=distribution,
            end=True, offset=True)

    for batch, width, distribution in ((8191, 4097, "normal"), (8192, 4097, "normal"),
                                       (8201, 8189, "negative-nan"), (8192, 8192, "signed-zeros-infs")):
        add("short-persistent", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((2047, 8193, "normal"), (2048, 8193, "normal"),
                                       (2049, 16384, "negative-nan")):
        add("short-persistent-wide", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width in ((4095, 16385), (4096, 16385), (4097, 65536)):
        add("packed-persistent-wide", batch, width, 512, end=True, offset=True)

    for batch, width, distribution in ((64, 2049, "normal"), (65, 4096, "normal"),
                                       (128, 4097, "negative-nan"), (129, 8192, "normal"),
                                       (64, 8193, "signed-zeros-infs"), (65, 16384, "normal")):
        add("ragged-latency", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((4095, 65537, "normal"), (4096, 65537, "positive-subnormals"),
                                       (4097, 83923, "negative-nan"), (4096, 131072, "signed-zeros-infs"),
                                       (8192, 65537, "normal")):
        add("wide-persistent", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((1, 32769, "normal"), (17, 45953, "negative-subnormals"),
                                       (48, 65536, "negative-nan"), (49, 65536, "signed-zeros-infs")):
        add("group-sampled", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((1, 16385, "zeros"), (8, 27131, "normal"),
                                       (17, 32768, "negative-nan"), (32, 32768, "signed-zeros-infs"),
                                       (33, 32768, "positive-subnormals")):
        add("wide-exact", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((16, 131073, "normal"), (17, 131073, "negative-nan"),
                                       (32, 191433, "negative-subnormals"), (64, 262144, "signed-zeros-infs"),
                                       (128, 262144, "normal")):
        add("wide-decode", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((2, 24576, "positive-subnormals"), (32, 24577, "normal"),
                                       (129, 131073, "negative-nan")):
        add("wide-capacity", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((17, 65537, "negative-nan"), (48, 65537, "normal"),
                                       (49, 32769, "negative-subnormals"), (64, 40963, "zeros"),
                                       (128, 131072, "signed-zeros-infs"), (129, 131072, "normal")):
        add("group-sampled-wide", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((3, 6145, "signed-zeros-infs"), (32, 7168, "negative-nan"),
                                       (1, 8193, "positive-subnormals"), (33, 10240, "normal"),
                                       (63, 10241, "negative-subnormals"), (64, 12288, "signed-zeros-infs")):
        add("fitted-vector", batch, width, 512, distribution=distribution, end=True, offset=True)
    for batch, width, distribution in ((129, 4097, "normal"), (257, 8192, "negative-nan"),
                                       (1024, 8192, "signed-zeros-infs"), (257, 8193, "negative-subnormals"),
                                       (511, 16384, "normal"), (513, 16385, "zeros"),
                                       (769, 32768, "positive-subnormals"), (1023, 32768, "negative-nan")):
        add("ragged-capacity-fit", batch, width, 512, distribution=distribution, end=True, offset=True)

    for batch, width, distribution in ((5, 2049, "normal"), (128, 3072, "signed-zeros-infs"),
                                       (2, 4097, "negative-nan"), (32, 6144, "positive-subnormals"),
                                       (65, 8193, "negative-nan"), (128, 12288, "normal"),
                                       (257, 10241, "normal"), (512, 12288, "positive-subnormals")):
        add("ragged-fit-geometry", batch, width, 512, distribution=distribution, end=True, offset=True)

    if dtype == torch.bfloat16:
        units = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        threshold = 8 * units
        for k in (513, 1024):
            for batch, width in ((threshold - 1, 65536), (threshold, 16384), (threshold, 16385),
                                 (threshold, 65536), (threshold, 65537)):
                add("compact-boundary", batch, width, k, end=True, offset=True, kind="compact",
                    quick=k == 1024 and width == 16385)
        limit = 16 * units // 39
        add("cooperative-boundary", limit + 1, 524288, 1024, end=True)
        add("cooperative-oom", limit, 524288, 1024, end=True, kind="oom")

    if dtype == torch.float32:
        for batch, width, k, variant, distribution in (
            (32, 129280, 1024, 4, "normal"),
            (32, 129280, 1024, 4, "quantized-normal"),
            (32, 129280, 1024, 4, "sparse-ones"),
            (32, 129280, 1024, 4, "negative-subnormals"),
            (32, 129280, 1024, 6, "zeros"),
            (32, 65792, 512, 6, "signed-zeros-infs"),
        ):
            add("full-row-wide", batch, width, k, variant=variant,
                distribution=distribution, offset=True,
                quick=distribution in ("normal", "quantized-normal", "sparse-ones", "negative-subnormals"))

    return [case for case in cases if case.quick] if quick else cases


def compact_case(p):
    t = generate_testcase(p)
    k, n = p.topk, p.vocab_size
    t.end[:7] = torch.tensor([0, k - 1, k, k + 1, n, n, n - 1], dtype=torch.int32, device=t.input.device)
    # A tie across the cutoff, an all-equal row, and a NaN outside the valid prefix.
    t.input[4:6].zero_()
    t.input[4, :k - 1] = 2
    t.input[4, k - 1:k + 9] = 1
    t.input[6, -1] = float("nan")
    return t


def length_case(p):
    return Testcase(
        input=generate_testcase(p).input,
        end=torch.tensor([0, p.topk - 1, p.topk, p.topk + 1, p.vocab_size],
                         dtype=torch.int32),
        output_idx_offset=torch.tensor([-1048576, -12345, 0, 12345, 1048576],
                                       dtype=torch.int32),
    )


def check_preallocated_reuse(p):
    t = length_case(p)
    increasing = (torch.arange(p.vocab_size, dtype=torch.int32) + 0x3F00)
    increasing = increasing.to(torch.int16).view(torch.bfloat16)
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
            t.input, p.topk, sorted=False, end=t.end,
            indices_type=p.out_idx_dtype, sorted_index=True,
            output_idx=output_idx, output_idx_offset=t.output_idx_offset,
            idx_oob_fill_value=p.idx_oob_fill_value,
            value_oob_fill_value=p.value_oob_fill_value,
            return_value=return_value, abort_when_nan_found=False,
            mode=p.mode,
        )
        if indices.data_ptr() != output_idx.data_ptr():
            raise AssertionError("preallocated output_idx storage was not reused")
        if indices.dtype != p.out_idx_dtype:
            raise AssertionError("preallocated output_idx dtype mismatch")

        valid = columns < t.end.clamp(max=p.topk).unsqueeze(1)
        starts = torch.zeros_like(t.end) if reverse else (t.end - p.topk).clamp(min=0)
        source_indices = columns + starts.unsqueeze(1)
        expected_indices = torch.where(
            valid, source_indices + t.output_idx_offset.unsqueeze(1),
            p.idx_oob_fill_value,
        ).to(p.out_idx_dtype)
        if not torch.equal(indices[~valid], torch.full_like(indices[~valid], p.idx_oob_fill_value)):
            raise AssertionError("padding sentinel changed; offsets must not apply to padding")
        if not torch.equal(indices, expected_indices) or not torch.equal(output_idx, expected_indices):
            raise AssertionError(f"preallocated indices mismatch (reverse={reverse})")
        if return_value:
            if values is None or values.dtype != p.dtype:
                raise AssertionError("returned values missing or wrong dtype")
            expected_values = t.input.gather(
                1, torch.where(valid, source_indices, 0)
            ).masked_fill(~valid, p.value_oob_fill_value)
            if not torch.equal(values, expected_values):
                raise AssertionError("preallocated gathered values or value padding mismatch")
        elif values is not None:
            raise AssertionError("return_value=False returned values")


@torch.inference_mode()
def run_case(case):
    p = case.param
    if case.kind == "reuse":
        check_preallocated_reuse(p)
    elif case.kind == "oom":
        t = generate_testcase(p)
        t.end[-1] = p.vocab_size
        out = torch.empty((p.batch_size, p.topk), dtype=p.out_idx_dtype, device=t.input.device)
        check_workspace_oom(lambda: call_topk(p, t, out), out, lambda result: check_result(p, t, result))
    elif case.kind == "compact":
        t = compact_case(p)
        check_result(p, t, call_topk(p, t))
    else:
        t = length_case(p) if case.kind == "lengths" else generate_testcase(p)
        check_result(p, t, call_topk(p, t))


@torch.inference_mode()
def check_fp32_mode_contracts(mode):
    # Signed-zero tie-breaking and smallest positive subnormal at the cutoff.
    x = torch.full((1, 1024), -1.0, dtype=torch.float32)
    x[0, :6] = torch.tensor([-0.0, 0.0, 1.0, 1.0, 0.0, 1.0e-45], dtype=torch.float32)
    for sorted_value in (False, True):
        p = TestParam(1, 1024, 5, 0, return_value=True, dtype=torch.float32,
                      out_idx_dtype=torch.int64, sorted_value=sorted_value, mode=mode)
        data = Testcase(x, None, None)
        v, i = call_topk(p, data)
        check_result(p, data, (v, i))
        if mode == "increase":
            expected = [2, 3, 5, 0, 1] if sorted_value else [0, 1, 2, 3, 5]
            assert i.tolist() == [expected], f"unexpected signed-zero order: {i.tolist()}"

    # Mode validation (Python & native) and preallocated output buffer overlap.
    ones = torch.ones((1, 1024), dtype=torch.float32)
    seq = torch.full((1,), 1024, dtype=torch.int32)
    pages = torch.arange(16, dtype=torch.int32).view(1, -1)
    for bad in ("steady", "steady_raw", "increase_raw", "unknown", 1, None):
        for fn in (
            lambda: deep_select.topk(ones, 512, mode=bad),
            lambda: deep_select.topk_decode(ones, seq, 512, mode=bad),
            lambda: deep_select.topk_page_transform(ones.bfloat16(), 512, page_table=pages, page_size=64, end=seq, mode=bad),
        ):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for mode={bad!r}")
    for dtype in (torch.bfloat16, torch.float16):
        for fn in (
            lambda: deep_select.topk(ones.to(dtype), 512, mode="increase"),
            lambda: deep_select.topk_decode(ones.to(dtype), seq, 512, mode="increase"),
        ):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for mode='increase' on {dtype}")
    try:
        deep_select.topk_page_transform(ones.bfloat16(), 512, page_table=pages, page_size=64, end=seq, mode="increase")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for paged mode='increase'")

    from deep_select import deep_select_ppu as native
    out1 = torch.empty((1, 512), dtype=torch.int32)
    for bad_int in (-1, 2, 3, 8):
        for fn in (
            lambda: native.topk(ones, 512, None, seq, False, False, None, out1, None, -1, -torch.inf, False, False, bad_int),
            lambda: native.topk_decode(ones, seq, 512, 1, out1, -1, False, bad_int),
        ):
            try:
                fn()
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"expected RuntimeError for native mode={bad_int}")
    for fn in (
        lambda: native.topk(ones.bfloat16(), 512, None, seq, False, False, None, out1, None, -1, -torch.inf, False, False, 1),
        lambda: native.topk_decode(ones.bfloat16(), seq, 512, 1, out1, -1, False, 1),
        lambda: native.topk_page_transform(ones.bfloat16(), 512, out1, 64, seq, False, out1, -1, False, 1),
    ):
        try:
            fn()
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError for unsupported native mode=1")

    # Clamped signed end values across register/stream/cooperative/value routes.
    for b, n, k, values in ((2, 65536, 512, False), (2, 4096, 2048, False), (4, 22784, 2048, False),
                            (80, 131072, 2048, False), (36, 24576, 512, False), (2, 65536, 512, True)):
        ramp = torch.arange(n, dtype=torch.float32).repeat(b, 1)
        end = torch.tensor([-2147483648, 2147483647], dtype=torch.int32).repeat(b // 2)
        p = TestParam(b, n, k, 0, return_value=values, dtype=torch.float32,
                      out_idx_dtype=torch.int32, enable_end_position=True, idx_oob_fill_value=-1,
                      value_oob_fill_value=float("-inf"), mode=mode)
        out = torch.full((b, k), -777, dtype=torch.int32)
        data = Testcase(ramp, end, None)
        res = call_topk(p, data, output_idx=out)
        assert res[1].data_ptr() == out.data_ptr()
        check_result(p, data, res)

    # Preallocated output_val/output_idx overlap rejection and disjoint view reuse.
    for dtype in (torch.bfloat16, torch.float32):
        inp = torch.ones((2, 1024), dtype=dtype)
        idx = torch.empty((2, 512), dtype=torch.int32)
        try:
            deep_select.topk(inp, 512, indices_type=torch.int32, output_idx=idx, output_val=idx.view(dtype)[:, :512])
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError on overlapping output_idx/output_val")
        buf = torch.empty((2, 2048), dtype=dtype)
        val, idx_view = buf[:, :512], buf[:, 1024:].view(torch.int32)[:, :512]
        v, i = deep_select.topk(inp, 512, indices_type=torch.int32, output_idx=idx_view, output_val=val,
                                mode=mode if dtype == torch.float32 else "fast")
        assert v.data_ptr() == val.data_ptr() and (v == 1).all().item() and ((i >= 0) & (i < 1024)).all().item()
        if dtype == torch.bfloat16:
            try:
                deep_select.topk(inp, 512, output_val=inp[:, :512])
            except RuntimeError:
                pass
            else:
                raise AssertionError("expected RuntimeError on BF16 input/output overlap")

    # MTP topk_decode contract: cutoff ties, signed-zero buckets, and short/long NaN semantics.
    for n in (1024, 4096, 8192, 16384, 32768, 65536):
        dx = torch.zeros((4, n), dtype=torch.float32)
        dx[:, -3:] = 1.0
        dseq = torch.tensor([512, n], dtype=torch.int32)
        dout = deep_select.topk_decode(dx, dseq, 512, 2, mode=mode)
        check_decode_result(dx, dseq, 512, 2, dout, idx_oob_fill_value=-1, mode=mode)

    gen = torch.Generator(device="cpu").manual_seed(100)
    rows = torch.randint(-4, 5, (160, 4097), generator=gen, device="cpu").float()
    rows[:, 1::5] = -0.0
    rows[:, 3::17] = 0.0
    rows[::2, -1] = -torch.inf
    zx = torch.full((160, 32768), -torch.inf, dtype=torch.float32)
    zx[:, :4097] = rows.to(zx.device)
    zseq = torch.full((80,), 4097, dtype=torch.int32)
    zout = deep_select.topk_decode(zx, zseq, 2048, 2, mode=mode)
    check_decode_result(zx, zseq, 2048, 2, zout, idx_oob_fill_value=-1, mode=mode)

    nx = torch.arange(24576, dtype=torch.float32).repeat(36, 1)
    nx[:, 0] = torch.nan
    nseq = torch.full((36,), 24576, dtype=torch.int32)
    nseq[0] = 512
    nout = torch.full((36, 512), 77, dtype=torch.int32)
    deep_select.topk_decode(nx, nseq, 512, mode=mode, output_idx=nout, idx_oob_fill_value=-9)
    check_decode_result(nx, nseq, 512, 1, nout, idx_oob_fill_value=-9, mode=mode)

    # Multi-CTA split recovery coherency across all 3 recover_split_tail_emit_m2 branches
    # (emit_ties, population <= RECOVER_PAIR_CAP, population > RECOVER_PAIR_CAP) with dirty reused output_idx.
    rec_b, rec_n, rec_k = 3, 1048576, 2048
    rx = torch.full((rec_b, rec_n), -10.0, dtype=torch.float32)
    rx[0].fill_(1.0)
    rx[0, torch.arange(32, dtype=torch.int64) * 32768 + 7] = 100.0
    stripe_cols = torch.arange(26, dtype=torch.int64) * 40000 + 500
    rx[1, stripe_cols] = 150.0
    rx[1, 2048:5048] = 10.0 + torch.arange(3000, dtype=torch.float32) * 1e-5
    rx[2, stripe_cols] = 150.0
    rx[2, 2048:8048] = 10.0 + torch.arange(6000, dtype=torch.float32) * 1e-5
    for seg in (0, 200, 400, 600, 800):
        h = ((seg * 2654435761) >> 16) & 0xffff
        start = (seg * 1024 + ((h * 1008) >> 16)) & ~3
        rx[1:, start : start + 16] = 200.0
    roff = torch.tensor([17, -13, 29], dtype=torch.int32)
    rp = TestParam(rec_b, rec_n, rec_k, 0, return_value=False, dtype=torch.float32,
                   out_idx_dtype=torch.int32, enable_output_idx_offset=True, mode=mode)
    rdata = Testcase(rx, None, roff)
    rout = torch.empty((rec_b, rec_k), dtype=torch.int32)
    for poison in (0x7777777, rec_n - 1):
        rout.fill_(poison)
        res = call_topk(rp, rdata, output_idx=rout)
        assert res[1].data_ptr() == rout.data_ptr()
        check_result(rp, rdata, res)
    device_module = torch.get_device_module(torch.accelerator.current_accelerator())
    rstream = device_module.Stream()
    with device_module.stream(rstream):
        rgraph = device_module.CUDAGraph()
        with device_module.graph(rgraph, stream=rstream):
            call_topk(rp, rdata, output_idx=rout)
        rout.fill_(0x5555555)
        rgraph.replay()
    rstream.synchronize()
    check_result(rp, rdata, (None, rout))

    # batch_size == 1 with stride(0) == 0 on output_idx must still honor mode="increase" ordering.
    for n, k, use_end, idx_dtype in (
        (32768, 512, False, torch.int32),
        (65536, 512, True, torch.int32),
        (131072, 2048, False, torch.int32),
        (262144, 2048, True, torch.int32),
        (32768, 512, False, torch.int64),
    ):
        sx = torch.linspace(-1.0, 1.0, n, dtype=torch.float32).flip(0).view(1, n).contiguous()
        sx[0, 100:100 + k // 2] = 5.0
        sx[0, n - k:n - k // 4] = 5.0
        sx[0, n - 32:] = 10.0
        send = torch.tensor([n - 7], dtype=torch.int32) if use_end else None
        sp = TestParam(1, n, k, 0, return_value=False, dtype=torch.float32,
                       out_idx_dtype=idx_dtype, enable_end_position=use_end, mode=mode)
        sout_buf = torch.full((k,), -999, dtype=idx_dtype)
        sout = sout_buf.as_strided((1, k), (0, 1))
        assert sout.stride(0) == 0
        sres = call_topk(sp, Testcase(sx, send, None), output_idx=sout)
        assert sres[1].data_ptr() == sout.data_ptr()
        check_result(sp, Testcase(sx, send, None), sres)

    for n, k in ((32768, 512), (131072, 2048)):
        dx0 = torch.linspace(-1.0, 1.0, n, dtype=torch.float32).flip(0).view(1, n).contiguous()
        dx0[0, 50:50 + k] = 4.0
        dx0[0, n - 64:] = 9.0
        dseq0 = torch.tensor([n - 3], dtype=torch.int32)
        dout_buf = torch.full((k,), -999, dtype=torch.int32)
        dout0 = dout_buf.as_strided((1, k), (0, 1))
        assert dout0.stride(0) == 0
        deep_select.topk_decode(dx0, dseq0, k, 1, mode=mode, output_idx=dout0)
        check_decode_result(dx0, dseq0, k, 1, dout0, idx_oob_fill_value=-1, mode=mode)

    # Sampler bucket path (!sorted_value && mode="increase"): ties, uniform bin bm_sort_dynamic_emit,
    # and bucket overflow retry -> retry_rows_and_sort_bm8k.
    for n, k, idx_dtype in (
        (65536, 2048, torch.int32),
        (131072, 2048, torch.int32),
        (131072, 2048, torch.int64),
        (131072, 4096, torch.int32),
        (262144, 2048, torch.int32),
        (262144, 4096, torch.int64),
    ):
        sb = 4
        bx = torch.empty((sb, n), dtype=torch.float32)
        bgen = torch.Generator(device="cpu").manual_seed(91000 + n + k)
        # Row 0: normal + signed zeros.
        bx[0] = torch.randn(n, generator=bgen, device="cpu").to(bx.device)
        bx[0, 0::1024] = -0.0
        bx[0, 512::1024] = 0.0
        # Row 1: quantized ties across cutoff.
        bx[1] = torch.randint(-8, 9, (n,), generator=bgen, device="cpu").float().to(bx.device)
        # Row 2: uniform bin with count in (FINISH_SORT_CAPACITY=2048, capacity=4*K] and emit < count,
        # triggering finish_buckets' bm_sort_dynamic_emit when N <= 131072.
        bx[2].fill_(-1.0)
        bx[2, 17:17 + k // 2] = 10.0
        bx[2, n - 3500:n] = 1.0
        # Row 3: dense clustered high values overflowing bin capacity to force retry_rows_and_sort_bm8k retry path.
        bx[3].fill_(-10.0)
        cluster = min(n - 1024, max(20000, 5 * k))
        bx[3, n - cluster:] = torch.linspace(5.0, 15.0, cluster, dtype=torch.float32, device=bx.device)
        boff = torch.tensor([0, 31, -19, 1024], dtype=torch.int32)
        bp = TestParam(sb, n, k, 0, return_value=True, sorted_value=False, sorted_index=False,
                       dtype=torch.float32, out_idx_dtype=idx_dtype, enable_output_idx_offset=True, mode=mode)
        bdata = Testcase(bx, None, boff)
        check_result(bp, bdata, call_topk(bp, bdata))

    # K in [513, 548] with N > 16384 (try_stream_smallk_1pass bitonic fallback boundary).
    for k in (513, 528, 548):
        for n in (32768, 163840):
            for b, use_end in ((1, False), (4, True)):
                kx = torch.randn((b, n), dtype=torch.float32)
                kx[:, ::97] = 3.5
                kend = torch.full((b,), n - 5, dtype=torch.int32) if use_end else None
                kp = TestParam(b, n, k, 0, return_value=False, dtype=torch.float32,
                               out_idx_dtype=torch.int32, enable_end_position=use_end, mode=mode)
                check_result(kp, Testcase(kx, kend, None), call_topk(kp, Testcase(kx, kend, None)))

    # SINGLE_TAIL geometry N in (8192, 8448], K = 512 with tail columns [8192, N) highest.
    for n in (8193, 8320, 8448):
        tx = torch.full((4, n), -1.0, dtype=torch.float32)
        tx[:, 8192:n] = 10.0
        tx[:, :600] = 2.0
        tend = torch.tensor([8192, n, n, min(n, 8257)], dtype=torch.int32)
        tp = TestParam(4, n, 512, 0, return_value=False, dtype=torch.float32,
                       out_idx_dtype=torch.int32, enable_end_position=True, mode=mode)
        check_result(tp, Testcase(tx, tend, None), call_topk(tp, Testcase(tx, tend, None)))

    print(f"PASS: fp32 mode={mode} contract and topk_decode checks", flush=True)


@torch.inference_mode()
def run_stream_checks(dtype, mode="fast"):
    device_module = torch.get_device_module(torch.accelerator.current_accelerator())
    stream = device_module.Stream()
    params = [
        TestParam(128, 16384, 512, 290, dtype=dtype,
                  return_value=return_value, enable_end_position=True,
                  enable_output_idx_offset=True, mode=mode)
        for return_value in (False, True)
    ]
    if dtype == torch.float32:
        params.extend(
            TestParam(32, 129280, 1024, 291 + int(sorted_value), dtype=dtype,
                      return_value=True, enable_output_idx_offset=True,
                      sorted_value=sorted_value, mode=mode)
            for sorted_value in (False, True)
        )
    for p in params:
        with device_module.stream(stream):
            data = generate_testcase(p)
            result = call_topk(p, data)
        stream.synchronize()
        check_result(p, data, result)

        graph = device_module.CUDAGraph()
        with device_module.graph(graph, stream=stream):
            result = call_topk(p, data, result[1])
        for _ in range(2):
            with device_module.stream(stream):
                data.input.neg_()
                graph.replay()
            stream.synchronize()
            check_result(p, data, result)
        print(f"PASS: non-default stream and graph replay dtype={dtype} mode={mode} "
              f"b={p.batch_size} n={p.vocab_size} k={p.topk} "
              f"return_value={p.return_value} sorted_value={p.sorted_value}", flush=True)

    if dtype == torch.float32:
        dx = torch.arange(1024, dtype=torch.float32).repeat(2, 1)
        dseq = torch.tensor([1024], dtype=torch.int32)
        k_cpu, nn_cpu = torch.tensor(512, device="cpu"), torch.tensor(2, device="cpu")
        for bad_args in ((k_cpu.to(dx.device), 2), (512, nn_cpu.to(dx.device))):
            try:
                deep_select.topk_decode(dx, dseq, *bad_args, mode=mode)
            except ValueError:
                pass
            else:
                raise AssertionError("expected ValueError for device scalar in topk_decode")
        with device_module.stream(stream):
            dout = deep_select.topk_decode(dx, dseq, 512, 2, mode=mode)
            dgraph = device_module.CUDAGraph()
            with device_module.graph(dgraph, stream=stream):
                deep_select.topk_decode(dx, dseq, k_cpu, nn_cpu, output_idx=dout, mode=mode)
        for length in (3, 1024, -2147483648):
            with device_module.stream(stream):
                dseq.fill_(length)
                dgraph.replay()
            stream.synchronize()
            check_decode_result(dx, dseq, 512, 2, dout, idx_oob_fill_value=-1, mode=mode)
        print(f"PASS: topk_decode graph replay mode={mode}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Bounded BF16 and FP32 DeepSelect correctness regression suite")
    parser.add_argument("--quick", action="store_true", help="Run the small initial regression subset")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--mode", choices=["fast", "increase"], default="fast")
    parser.add_argument("--stream-only", action="store_true", help="Check non-default streams and graph replay")
    args = parser.parse_args()
    if args.mode == "increase" and args.dtype != "fp32":
        parser.error("--mode increase requires --dtype fp32")
    torch.set_default_device(torch.accelerator.current_accelerator())
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    if args.stream_only:
        return run_stream_checks(dtype, args.mode)
    rc = run_cases(build_cases(args.quick, dtype, args.mode))
    if rc == 0 and dtype == torch.float32:
        check_fp32_mode_contracts(args.mode)
    return rc


def run_cases(cases, run_to_finish=False):
    failures = 0
    for number, case in enumerate(cases, 1):
        print(f"[{number}/{len(cases)}] {case.name} seed={case.param.seed}", flush=True)
        try:
            run_case(case)
        except Exception as exc:
            print(f"FAIL: {case.name}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            failures += 1
            if not run_to_finish:
                return 1
    if failures:
        print(f"FAIL: {failures}/{len(cases)} cases")
        return 1
    print(f"PASS: all {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
