"""Shared test utilities: score distributions, input builders, oracles, and guards."""

from contextlib import contextmanager
from dataclasses import dataclass
import random

import torch

import deep_select


@dataclass
class TestParam:
    __test__ = False
    batch_size: int
    vocab_size: int
    topk: int
    seed: int
    sorted_index: bool = False
    return_value: bool = False
    dtype: torch.dtype = torch.bfloat16
    out_idx_dtype: torch.dtype = torch.int32
    enable_end_position: bool = False
    enable_output_idx_offset: bool = False
    distribution: str = "normal"
    idx_oob_fill_value: int = -2000003
    value_oob_fill_value: float = -17.0
    sorted_value: bool = False
    mode: str = "fast"


@dataclass
class Testcase:
    __test__ = False
    input: torch.Tensor
    end: torch.Tensor | None
    output_idx_offset: torch.Tensor | None


def current_device() -> torch.device:
    return torch.accelerator.current_accelerator()


def sm_count() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def resolve_batch(spec) -> int:
    """Resolve an int batch size or ('sm', factor) into a concrete batch size."""
    if isinstance(spec, tuple):
        kind, val = spec
        units = sm_count()
        if kind == "sm":
            return val * units
        if kind == "sm_minus":
            return val * units - 1
        if kind == "coop":
            return 16 * units // 39 + val
    return int(spec)


def aligned_scores_empty(rows: int, cols: int, dtype: torch.dtype, device=None) -> torch.Tensor:
    dev = current_device() if device is None else device
    align = deep_select.get_stride_requirement()[0] // dtype.itemsize
    stride = (cols + align - 1) // align * align
    return torch.empty((rows, stride), dtype=dtype, device=dev)[:, :cols]


def fill_scores(x: torch.Tensor, distribution: str, seed: int) -> None:
    if distribution == "normal":
        x.copy_(torch.randn_like(x))
        return
    if distribution == "quantized-normal":
        x.copy_(torch.randn_like(x).mul_(16).round_())
        return
    if distribution == "sparse-ones":
        x.copy_((torch.rand_like(x) < 0.01).to(x.dtype))
        return
    if distribution in ("ascending", "descending"):
        cols = torch.arange(x.size(1), dtype=torch.float32, device=x.device)
        if distribution == "descending":
            cols = cols.flip(0)
        rows = torch.arange(x.size(0), dtype=torch.float32, device=x.device).unsqueeze(1)
        x.copy_((cols.unsqueeze(0) + rows).to(x.dtype))
        return

    mantissa_bits, bits_dtype = (23, torch.int32) if x.dtype == torch.float32 else (7, torch.int16)
    sign, inf, norm = 1 << (mantissa_bits + 8), 0xFF << mantissa_bits, 1 << mantissa_bits
    bits = x.view(bits_dtype)
    if distribution == "narrow-mantissa":
        base = 0x3F800000 if x.dtype == torch.float32 else 0x3F80
        span = 65536 if x.dtype == torch.float32 else 128
        bits.copy_(torch.randint(base, base + span, x.shape, device=x.device).to(bits_dtype))
        return

    ranges = {"zeros": (0, 1), "positive-subnormals": (1, norm), "negative-subnormals": (sign + 1, sign + norm)}
    if distribution in ranges:
        bits.copy_(torch.randint(*ranges[distribution], x.shape, device=x.device).to(bits_dtype))
        return

    hotspots = {
        "signed-zeros-infs": (0, sign, inf, sign | inf),
        "positive-nan": (inf + 1,),
        "negative-nan": (sign | (inf + 1),),
    }[distribution]
    perm = torch.randn(x.shape, device=x.device).argsort(dim=1)
    start = 0
    for value in hotspots:
        idx = perm[:, start:start + 8]
        bits.scatter_(1, idx, torch.full_like(idx, value).to(bits_dtype))
        start += 8
    upper = inf + 1 if distribution == "signed-zeros-infs" else inf + 2
    positive_count = random.Random(seed).randint(0, x.size(1) - start)
    for idx, low in ((perm[:, start:start + positive_count], 0), (perm[:, start + positive_count:], sign)):
        values = torch.randint(low, low + upper, idx.shape, device=x.device).to(bits_dtype)
        bits.scatter_(1, idx, values)


def generate_testcase(p: TestParam) -> Testcase:
    torch.manual_seed(p.seed)
    dev = current_device()
    scores = aligned_scores_empty(p.batch_size, p.vocab_size, p.dtype, device=dev)
    fill_scores(scores, p.distribution, p.seed)
    end = torch.randint(p.vocab_size, (p.batch_size,), dtype=torch.int32, device=dev) if p.enable_end_position else None
    offset = torch.randint(-(2**30), 2**30, (p.batch_size,), dtype=torch.int32, device=dev) if p.enable_output_idx_offset else None
    return Testcase(scores, end, offset)


def make_length_case(p: TestParam) -> Testcase:
    return Testcase(
        input=generate_testcase(p).input,
        end=torch.tensor([0, p.topk - 1, p.topk, p.topk + 1, p.vocab_size], dtype=torch.int32),
        output_idx_offset=torch.tensor([-1048576, -12345, 0, 12345, 1048576], dtype=torch.int32),
    )


def make_compact_case(p: TestParam) -> Testcase:
    t = generate_testcase(p)
    k, n = p.topk, p.vocab_size
    t.end[:7] = torch.tensor([0, k - 1, k, k + 1, n, n, n - 1], dtype=torch.int32, device=t.input.device)
    t.input[4:6].zero_()
    t.input[4, :k - 1] = 2
    t.input[4, k - 1:k + 9] = 1
    t.input[6, -1] = float("nan")
    return t


def call_topk(p: TestParam, data: Testcase, output_idx=None, output_val=None):
    return deep_select.topk(
        data.input, p.topk, sorted=p.sorted_value, end=data.end, indices_type=p.out_idx_dtype,
        sorted_index=p.sorted_index, output_idx=output_idx, output_idx_offset=data.output_idx_offset,
        idx_oob_fill_value=p.idx_oob_fill_value, value_oob_fill_value=p.value_oob_fill_value,
        return_value=p.return_value, abort_when_nan_found=False, output_val=output_val, mode=p.mode,
    )


def make_param(
    batch, width: int, k: int, *, dtype: torch.dtype, mode: str = "fast",
    variant: int = 0, distribution: str = "normal", end: bool = False,
    offset: bool = False, sorted_value: bool = False, seed: int = 890000,
) -> TestParam:
    return TestParam(
        batch_size=resolve_batch(batch), vocab_size=width, topk=k, seed=seed,
        sorted_index=bool(variant & 1), return_value=bool(variant & 4),
        dtype=dtype, out_idx_dtype=torch.int64 if variant & 2 else torch.int32,
        enable_end_position=end, enable_output_idx_offset=offset,
        distribution=distribution, sorted_value=sorted_value, mode=mode,
    )


def run_and_check(p: TestParam, data: Testcase | None = None, *, check_sorted_pair: bool = True) -> None:
    """Run topk with read-only input check; for FP32 value-returning unsorted-index calls, also verify sorted=True."""
    cases = [p]
    if check_sorted_pair and p.dtype == torch.float32 and p.return_value and not p.sorted_index and not p.sorted_value:
        cases.append(TestParam(**{**p.__dict__, "sorted_value": True, "seed": p.seed + 1}))
    for param in cases:
        t = generate_testcase(param) if data is None else data
        with assert_readonly(input=t.input, end=t.end, offset=t.output_idx_offset):
            res = call_topk(param, t)
        check_result(param, t, res)


def _bits_view(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    return t


def snapshot_readonly(tensors, max_numel: int = 4_000_000):
    return [(name, t, t.detach().clone()) for name, t in tensors if t is not None and t.numel() <= max_numel]


def check_readonly(snaps) -> None:
    for name, tensor, expected in snaps:
        assert torch.equal(_bits_view(tensor), _bits_view(expected)), f"read-only input '{name}' was modified in place"


@contextmanager
def assert_readonly(*tensors, max_numel: int = 4_000_000, **named_tensors):
    items = [(f"arg{i}", t) for i, t in enumerate(tensors)] + list(named_tensors.items())
    snaps = snapshot_readonly(items, max_numel=max_numel)
    yield
    check_readonly(snaps)


def check_workspace_oom(launch, output, check, label="BF16", extra_outputs=()) -> None:
    """Verify a preallocated call before and after forcing a workspace OOM."""
    dev = torch.cuda
    dev.reset_peak_memory_stats()
    before = dev.memory_stats()
    result = launch()
    dev.synchronize()
    after = dev.memory_stats()
    size = after["requested_bytes.all.peak"] - before["requested_bytes.all.current"]
    assert size > 0 and after["num_ooms"] == before["num_ooms"], "expected a workspace allocation"
    check(result)

    output.fill_(-2)
    for buf in extra_outputs:
        buf.fill_(-2)
    dev.synchronize()
    previous = dev.get_per_process_memory_fraction()
    dev.empty_cache()
    retained = []
    try:
        dev.set_per_process_memory_fraction(0.0)
        for _ in range(dev.memory_reserved() // size + 1):
            try:
                retained.append(torch.empty(size, dtype=torch.uint8, device=output.device))
            except torch.OutOfMemoryError:
                break
        else:
            raise AssertionError("could not force a workspace OOM")
        ooms = dev.memory_stats()["num_ooms"]
        result = launch()
        dev.synchronize()
        assert dev.memory_stats()["num_ooms"] == ooms + 1, "workspace OOM fallback was not exercised"
    finally:
        dev.set_per_process_memory_fraction(previous)
        retained.clear()
        dev.empty_cache()
    check(result)
    print(f"PASS: {label} workspace OOM fallback, shape={tuple(output.shape)}, workspace={size} bytes", flush=True)


def check_topk_stream_and_graph(p: TestParam) -> None:
    device_module = torch.get_device_module(current_device())
    stream = device_module.Stream()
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


def _assert_topk_set_and_cutoff(scores, in_range, picked, src, selecting, vocab_size, mode, prefix="") -> None:
    if not selecting.any():
        return
    remaining = scores.masked_fill(~in_range, -torch.inf)
    remaining.scatter_(1, src, -torch.inf)
    assert (picked.amin(dim=1) >= remaining.amax(dim=1))[selecting].all(), f"{prefix}omitted a higher score"
    if mode == "increase":
        columns = torch.arange(vocab_size, device=scores.device)
        threshold = picked.amin(dim=1, keepdim=True)
        max_sel_tie = src.masked_fill(picked != threshold, -1).amax(dim=1)
        unselected = in_range.clone()
        unselected.scatter_(1, src, False)
        unsel_tie = unselected & (scores == threshold)
        min_unsel_tie = columns.expand_as(scores).masked_fill(~unsel_tie, vocab_size).amin(dim=1)
        assert (max_sel_tie < min_unsel_tie)[selecting].all(), f"{prefix}increase cutoff tie-break"


def check_result(p: TestParam, data: Testcase, result) -> None:
    values, indices = result
    assert indices.shape == (p.batch_size, p.topk) and indices.dtype == p.out_idx_dtype, "index shape or dtype"
    assert (values is not None) == p.return_value, "return_value"
    if p.return_value:
        assert values.shape == indices.shape and values.dtype == data.input.dtype, "value shape or dtype"

    columns = torch.arange(p.vocab_size, device=indices.device)
    slots = torch.arange(p.topk, device=indices.device)
    chunk = max(1, (4 << 20) // p.vocab_size)
    for start in range(0, p.batch_size, chunk):
        rows = slice(start, start + chunk)
        scores, idx = data.input[rows], indices[rows]
        end = data.end[rows] if data.end is not None else torch.full_like(idx[:, 0], p.vocab_size)
        if p.dtype == torch.float32:
            end = end.clamp(0, p.vocab_size)
        in_range = columns < end[:, None]
        nan_rows = (scores.isnan() & in_range).any(dim=1)
        if p.dtype == torch.bfloat16:
            nan_rows &= end > p.topk
        assert (idx[nan_rows, 0] == 0x3F3F3F3F).all(), "NaN sentinel"
        active = ~nan_rows[:, None]
        valid = slots < end[:, None]
        assert (idx[active & ~valid] == p.idx_oob_fill_value).all(), "index padding"

        src = idx.long()
        if data.output_idx_offset is not None:
            src = src - data.output_idx_offset[rows, None]
        assert ((src >= 0) & (src < end[:, None]))[valid & active].all(), "index out of bounds"
        ordered = src.masked_fill(~valid, p.vocab_size).sort(dim=1).values
        assert (ordered[:, 1:] != ordered[:, :-1])[valid[:, 1:] & active].all(), "duplicate index"
        if p.sorted_value:
            assert (values[rows][:, :-1] >= values[rows][:, 1:])[valid[:, 1:] & active].all(), "value order"
            if p.mode == "increase":
                eq_val = values[rows][:, :-1] == values[rows][:, 1:]
                assert ((~eq_val) | (src[:, :-1] < src[:, 1:]))[valid[:, 1:] & active].all(), "increase sorted tie order"
        if p.sorted_index or (p.mode == "increase" and not p.sorted_value):
            assert (src == ordered)[valid & active].all(), "index order"

        safe_idx = src.masked_fill(~(valid & active), 0)
        picked = scores.gather(1, safe_idx)
        if p.return_value:
            expected = picked.masked_fill(~valid, p.value_oob_fill_value)
            assert torch.equal(
                values[rows][~nan_rows].view(torch.int16),
                expected[~nan_rows].view(torch.int16),
            ), "gathered value or padding"

        selecting = (end > p.topk) & ~nan_rows
        _assert_topk_set_and_cutoff(scores, in_range, picked, safe_idx, selecting, p.vocab_size, p.mode)


def check_decode_result(logits, seq_lens, topk, next_n, indices, idx_oob_fill_value=-1, mode="increase") -> None:
    bs, vocab_size = logits.shape
    assert indices.shape == (bs, topk) and indices.dtype == torch.int32, "decode index shape or dtype"
    rows = torch.arange(bs, device=logits.device)
    ends = (seq_lens.long()[rows // next_n] - next_n + (rows % next_n) + 1).clamp(0, vocab_size)
    columns = torch.arange(vocab_size, device=logits.device)
    slots = torch.arange(topk, device=logits.device)
    chunk = max(1, (4 << 20) // max(1, vocab_size))
    for start in range(0, bs, chunk):
        sl = slice(start, start + chunk)
        scores, idx, end = logits[sl], indices[sl], ends[sl]
        in_range = columns < end[:, None]
        nan_rows = (scores.isnan() & in_range).any(dim=1) & (end > topk)
        assert (idx[nan_rows, 0] == 0x3F3F3F3F).all(), "decode NaN sentinel"
        if topk > 1:
            assert (idx[nan_rows, 1:] == idx_oob_fill_value).all(), "decode NaN tail fill"
        short = (end <= topk) & ~nan_rows
        if short.any():
            expected_short = torch.where(slots < end[short, None], slots.to(torch.int32), idx_oob_fill_value)
            assert torch.equal(idx[short], expected_short), "decode short row"
        selecting = (end > topk) & ~nan_rows
        if selecting.any():
            sel_scores, sel_idx, sel_end = scores[selecting], idx[selecting].long(), end[selecting]
            sel_in_range = columns < sel_end[:, None]
            assert ((sel_idx >= 0) & (sel_idx < sel_end[:, None])).all(), "decode index out of bounds"
            ordered = sel_idx.sort(dim=1).values
            assert (ordered[:, 1:] > ordered[:, :-1]).all(), "decode duplicate index"
            if mode == "increase":
                assert torch.equal(sel_idx, ordered), "decode increase index order"
            picked = sel_scores.gather(1, sel_idx)
            all_true = torch.ones((sel_scores.size(0),), dtype=torch.bool, device=logits.device)
            _assert_topk_set_and_cutoff(sel_scores, sel_in_range, picked, sel_idx, all_true, vocab_size, mode, prefix="decode ")
