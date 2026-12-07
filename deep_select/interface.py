import functools
from typing import Optional, Tuple

import torch

from . import deep_select_ppu as _backend


@functools.lru_cache(maxsize=1)
def get_stride_requirement() -> Tuple[int, int]:
    """Return the input and output row stride alignments in bytes."""
    return _backend.get_alignment_requirement()


def topk(
    input: torch.Tensor,
    topk: int,
    sorted: bool = False,
    begin: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    hint: Optional[torch.Tensor] = None,
    output_idx: Optional[torch.Tensor] = None,
    output_idx_offset: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
    return_value: bool = True,
    abort_when_nan_found: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Select up to `topk` scores from each row of a BF16 or FP32 matrix.

    BF16 tensors need 16-byte aligned base addresses. FP32 tensors may use
    element-aligned addresses. Both require contiguous last dimensions and
    row strides aligned as returned by `get_stride_requirement()`. FP32
    index-only, unsorted INT32 K512 calls with explicit `end` and widths
    513–131072 also accept unaligned input row strides when input rows are
    disjoint. `end` is a contiguous int32 vector of valid
    row lengths in [0, input.size(1)], defaulting to the full width.

    Returns (values, indices) of shape [batch, topk]. Indices use int32 or
    int64 and can be written into the supplied `output_idx`. With FP32,
    `output_idx` may overlap input scores, lengths, or index offsets. The
    results are written after the overlapped data is read. Equal scores
    may return any valid tied index. `sorted_index` sorts the chosen indices,
    and `output_idx_offset` adds a contiguous int32 per-row offset to valid
    indices. Short rows place valid entries first and use the configured
    fill values for padding. With `return_value=False`, values is None.

    `sorted=True` is supported for FP32 when returning values and cannot be
    combined with `sorted_index=True`. BF16 requires `sorted=False`.
    `begin` and `hint` must be None. A valid NaN aborts the kernel if
    `abort_when_nan_found` is True, or writes 0x3F3F3F3F to the first output
    index otherwise. BF16 skips this check on rows with at most `topk`
    elements; FP32 also checks these short rows. FP16 is not supported.
    """
    if begin is not None or hint is not None:
        raise ValueError("begin and hint must be None")
    if output_idx is not None and output_idx.dtype != indices_type:
        raise TypeError("output_idx.dtype must match indices_type")
    batch_size = input.shape[0]

    def get_empty_and_aligned_tensor(dim0: int, dim1: int, device: torch.device, dtype: torch.dtype):
        output_stride_requirement_bytes = get_stride_requirement()[1]
        output_stride_requirement = output_stride_requirement_bytes // dtype.itemsize
        assert output_stride_requirement > 0
        dim1_rounded = (dim1 + output_stride_requirement - 1) // output_stride_requirement * output_stride_requirement
        return torch.empty((dim0, dim1_rounded), device=device, dtype=dtype)[:, :dim1]

    output_val = get_empty_and_aligned_tensor(batch_size, topk, device=input.device, dtype=input.dtype) if return_value else None
    if output_idx is None:
        output_idx = get_empty_and_aligned_tensor(batch_size, topk, device=input.device, dtype=indices_type)
    backend_args = (
        input,
        topk,
        begin, end,
        sorted, sorted_index,
        output_val, output_idx,
        output_idx_offset,
        idx_oob_fill_value,
        value_oob_fill_value,
        return_value,
        abort_when_nan_found,
    )
    _backend.topk(*backend_args)
    return output_val, output_idx


def topk_page_transform(
    input: torch.Tensor,
    topk: int,
    *,
    page_table: torch.Tensor,
    page_size: int,
    end: Optional[torch.Tensor] = None,
    sorted_index: bool = False,
    output_idx: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = -1,
    abort_when_nan_found: bool = False,
) -> torch.Tensor:
    """Select BF16 scores and write physical int32 KV slots in a single kernel.

    Each valid length in ``end`` is clamped to [0, width]. ``sorted_index``
    sorts by logical position before mapping. Slots beyond a row's end use the fill.
    ``output_idx`` must be disjoint from the scores, page table, and lengths.
    Rows with more than ``topk`` valid scores are checked for NaN. A NaN
    aborts the kernel when ``abort_when_nan_found`` is True. Otherwise every
    output in that row is the physical slot for logical position 0.
    """
    if output_idx is None:
        output_idx = torch.empty((input.size(0), topk), dtype=torch.int32, device=input.device)
    _backend.topk_page_transform(input, topk, page_table, page_size, end, sorted_index,
                                 output_idx, idx_oob_fill_value, abort_when_nan_found)
    return output_idx
