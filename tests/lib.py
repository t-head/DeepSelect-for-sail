from dataclasses import dataclass
import random

import torch

import deep_select


@dataclass
class TestParam:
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
    input: torch.Tensor
    end: torch.Tensor | None
    output_idx_offset: torch.Tensor | None


def fill_scores(x, distribution, seed):
    if distribution == "normal":
        x.copy_(torch.randn_like(x))
        return
    if distribution == "quantized-normal":
        x.copy_(torch.randn_like(x).mul_(16).round_())
        return
    if distribution == "sparse-ones":
        x.copy_((torch.rand_like(x) < 0.01).to(x.dtype))
        return
    mantissa_bits, bits_dtype = (23, torch.int32) if x.dtype == torch.float32 else (7, torch.int16)
    sign, inf, norm = 1 << (mantissa_bits + 8), 0xFF << mantissa_bits, 1 << mantissa_bits
    ranges = {"zeros": (0, 1), "positive-subnormals": (1, norm), "negative-subnormals": (sign + 1, sign + norm)}
    bits = x.view(bits_dtype)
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


def generate_testcase(p):
    torch.manual_seed(p.seed)
    alignment = deep_select.get_stride_requirement()[0] // p.dtype.itemsize
    stride = (p.vocab_size + alignment - 1) // alignment * alignment
    scores = torch.empty((p.batch_size, stride), dtype=p.dtype, device=torch.accelerator.current_accelerator())[:, :p.vocab_size]
    fill_scores(scores, p.distribution, p.seed)
    end = torch.randint(p.vocab_size, (p.batch_size,), dtype=torch.int32, device=torch.accelerator.current_accelerator()) if p.enable_end_position else None
    offset = torch.randint(-2**30, 2**30, (p.batch_size,), dtype=torch.int32, device=torch.accelerator.current_accelerator()) if p.enable_output_idx_offset else None
    return Testcase(scores, end, offset)


def call_topk(p, data, output_idx=None, output_val=None):
    return deep_select.topk(
        data.input, p.topk, sorted=p.sorted_value, end=data.end, indices_type=p.out_idx_dtype, sorted_index=p.sorted_index,
        output_idx=output_idx, output_idx_offset=data.output_idx_offset, idx_oob_fill_value=p.idx_oob_fill_value,
        value_oob_fill_value=p.value_oob_fill_value, return_value=p.return_value, abort_when_nan_found=False,
        output_val=output_val, mode=p.mode,
    )


def check_workspace_oom(launch, output, check):
    """Check a BF16 call with preallocated output before and after a workspace OOM."""
    dev = torch.cuda
    dev.reset_peak_memory_stats()
    before = dev.memory_stats()
    result = launch()
    dev.synchronize()
    after = dev.memory_stats()
    size = after["requested_bytes.all.peak"] - before["requested_bytes.all.current"]
    assert size > 0 and after["num_ooms"] == before["num_ooms"], "expected a workspace allocation"
    check(result)

    # A successful first call must not mask missing writes in the fallback.
    output.fill_(-2)
    dev.synchronize()
    previous = dev.get_per_process_memory_fraction()
    dev.empty_cache()
    retained = []
    try:
        dev.set_per_process_memory_fraction(0.0)
        # The quota only limits new segments. Occupy reusable workspace-sized blocks.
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
    check(result)
    print(f"PASS: BF16 workspace OOM fallback, shape={tuple(output.shape)}, workspace={size} bytes")


def check_result(p, data, result):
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
            # BF16 skips the NaN check on rows with at most K elements, so their outputs remain checkable.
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
            assert torch.equal(values[rows][~nan_rows].view(torch.int16),
                               expected[~nan_rows].view(torch.int16)), "gathered value or padding"

        # Rows with at most K elements are covered by bounds, uniqueness and padding.
        selecting = (end > p.topk) & ~nan_rows
        remaining = scores.masked_fill(~in_range, -torch.inf)
        remaining.scatter_(1, safe_idx, -torch.inf)
        assert (picked.amin(dim=1) >= remaining.amax(dim=1))[selecting].all(), "omitted a higher score"
        if p.mode == "increase" and selecting.any():
            threshold = picked.amin(dim=1, keepdim=True)
            max_sel_tie = src.masked_fill(picked != threshold, -1).amax(dim=1)
            unselected = in_range.clone()
            unselected.scatter_(1, safe_idx, False)
            unsel_tie = unselected & (scores == threshold)
            min_unsel_tie = columns.expand_as(scores).masked_fill(~unsel_tie, p.vocab_size).amin(dim=1)
            assert (max_sel_tie < min_unsel_tie)[selecting].all(), "increase cutoff tie-break"


def check_decode_result(logits, seq_lens, topk, next_n, indices, idx_oob_fill_value=-1, mode="increase"):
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
            short_valid = slots < end[short, None]
            expected_short = torch.where(short_valid, slots.to(torch.int32), idx_oob_fill_value)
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
            remaining = sel_scores.masked_fill(~sel_in_range, -torch.inf)
            remaining.scatter_(1, sel_idx, -torch.inf)
            assert (picked.amin(dim=1) >= remaining.amax(dim=1)).all(), "decode omitted a higher score"
            if mode == "increase":
                threshold = picked.amin(dim=1, keepdim=True)
                max_sel_tie = sel_idx.masked_fill(picked != threshold, -1).amax(dim=1)
                unselected = sel_in_range.clone()
                unselected.scatter_(1, sel_idx, False)
                unsel_tie = unselected & (sel_scores == threshold)
                min_unsel_tie = columns.expand_as(sel_scores).masked_fill(~unsel_tie, vocab_size).amin(dim=1)
                assert (max_sel_tie < min_unsel_tie).all(), "decode increase cutoff tie-break"
