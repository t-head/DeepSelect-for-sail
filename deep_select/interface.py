import functools
from typing import Optional, Tuple

import torch

from . import deep_select_ppu as _backend


@functools.lru_cache(maxsize=1)
def get_stride_requirement() -> Tuple[int, int]:
    """Return the input and output row stride alignments in bytes."""
    return _backend.get_alignment_requirement()


_MODE_MAP = {"fast": 0, "increase": 1}


def _resolve_mode(mode: str) -> int:
    if not isinstance(mode, str) or mode not in _MODE_MAP:
        raise ValueError(f"mode must be 'fast' or 'increase', got {mode!r}")
    return _MODE_MAP[mode]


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
    output_val: Optional[torch.Tensor] = None,
    mode: str = "fast",
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Select up to `topk` scores from each row of a BF16 or FP32 matrix.

    BF16 tensors need 16-byte aligned base addresses. FP32 tensors may use
    element-aligned addresses. Both require contiguous last dimensions and
    row strides aligned as returned by `get_stride_requirement()`. FP32
    index-only, unsorted INT32 K512 calls with explicit `end` and widths
    513–131072 also accept unaligned input row strides when input rows are
    disjoint. `end` is a contiguous int32 vector of valid
    row lengths, defaulting to the full width. FP32 clamps lengths to
    [0, input.size(1)]. Supply in-range lengths for BF16.

    Returns (values, indices) of shape [batch, topk]. Indices use int32 or
    int64 and can be written into the supplied `output_idx`. With FP32,
    `output_idx` may overlap input scores, lengths, or index offsets. The
    results are written after the overlapped data is read. `output_val`
    optionally supplies an aligned [batch, topk] tensor of the input dtype
    when returning values. The two outputs must be disjoint. BF16 outputs
    must also be disjoint from all inputs. `sorted_index` sorts the chosen indices,
    and `output_idx_offset` adds a contiguous int32 per-row offset to valid
    indices. Short rows place valid entries first and use the configured
    fill values for padding. With `return_value=False`, values is None.

    The default `mode="fast"` permits any ties. Only FP32 supports
    `mode="increase"`. It chooses the smallest logical indices at the cutoff,
    treating signed zeros as equal. Results are in increasing index order
    unless `sorted=True` requests descending scores with equal scores ordered
    by increasing index.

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
    if return_value:
        if output_val is not None and output_val.dtype != input.dtype:
            raise TypeError("output_val.dtype must match input.dtype")
    elif output_val is not None:
        raise ValueError("output_val must be None when return_value is False")
    mode_id = _resolve_mode(mode)
    if input.dtype != torch.float32 and mode_id != 0:
        raise ValueError(
            f"Only torch.float32 supports mode='increase' (got dtype={input.dtype}, mode={mode!r})"
        )
    batch_size = input.shape[0]

    def get_empty_and_aligned_tensor(dim0: int, dim1: int, device: torch.device, dtype: torch.dtype):
        output_stride_requirement_bytes = get_stride_requirement()[1]
        output_stride_requirement = output_stride_requirement_bytes // dtype.itemsize
        assert output_stride_requirement > 0
        dim1_rounded = (dim1 + output_stride_requirement - 1) // output_stride_requirement * output_stride_requirement
        return torch.empty((dim0, dim1_rounded), device=device, dtype=dtype)[:, :dim1]

    if return_value and output_val is None:
        output_val = get_empty_and_aligned_tensor(batch_size, topk, device=input.device, dtype=input.dtype)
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
        mode_id,
    )
    _backend.topk(*backend_args)
    return output_val, output_idx


def _decode_scalar(value: int | torch.Tensor, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.numel() != 1:
            raise ValueError(f"{name} must be a Python int or a single CPU integer tensor")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def topk_decode(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int | torch.Tensor,
    next_n: int | torch.Tensor = 1,
    *,
    output_idx: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = -1,
    abort_when_nan_found: bool = False,
    mode: str = "increase",
) -> torch.Tensor:
    """Select top-k FP32 indices under the MTP decode `seq_lens / next_n` contract.

    Defaults to `mode="increase"`. `mode` follows `topk`.
    Pass topk and next_n as Python integers or single-element CPU integer
    tensors. These are fixed at graph capture. Device seq_lens can change
    between replays. The optional output_idx is int32 [rows, topk].

    Computes `len = clamp(seq_lens[row // next_n] - next_n + (row % next_n) + 1, 0, SEQLEN)`
    on device with zero preprocessing kernels. Rows with `0 < len <= topk` emit `0..len-1`
    plus `idx_oob_fill_value` without reading `logits` or checking NaN. Rows with `len > topk`
    that contain NaN in `[0, len)` write `0x3F3F3F3F` at slot 0 and fill slots `1..topk-1`
    with `idx_oob_fill_value` when `abort_when_nan_found=False`.
    """
    if logits.dtype != torch.float32:
        raise ValueError(f"topk_decode only supports torch.float32 logits, got {logits.dtype}")
    mode_id = _resolve_mode(mode)
    k = _decode_scalar(topk, "topk")
    nn = _decode_scalar(next_n, "next_n")
    if k not in (512, 1024, 2048):
        raise ValueError(f"topk must be 512, 1024, or 2048, got {k}")
    if output_idx is None:
        output_idx = torch.empty((logits.shape[0], k), dtype=torch.int32, device=logits.device)
    _backend.topk_decode(
        logits,
        seq_lens,
        k,
        nn,
        output_idx,
        idx_oob_fill_value,
        abort_when_nan_found,
        mode_id,
    )
    return output_idx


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
    mode: str = "fast",
) -> torch.Tensor:
    """Select BF16 scores and write physical int32 KV slots in a single kernel.

    Each valid length in ``end`` is clamped to [0, width]. ``sorted_index``
    sorts by logical position before mapping. Slots beyond a row's end use the fill.
    ``output_idx`` must be disjoint from the scores, page table, and lengths.
    Rows with more than ``topk`` valid scores are checked for NaN. A NaN
    aborts the kernel when ``abort_when_nan_found`` is True. Otherwise every
    output in that row is the physical slot for logical position 0.
    Only ``mode='fast'`` is supported in this version.
    """
    mode_id = _resolve_mode(mode)
    if mode_id != 0:
        raise ValueError("topk_page_transform only supports mode='fast' in this version")
    if output_idx is None:
        output_idx = torch.empty((input.size(0), topk), dtype=torch.int32, device=input.device)
    _backend.topk_page_transform(input, topk, page_table, page_size, end, sorted_index,
                                 output_idx, idx_oob_fill_value, abort_when_nan_found, mode_id)
    return output_idx


def topk_fp16(
    score: torch.Tensor,
    topk: int,
    *,
    valid_pages_per_token: Optional[torch.Tensor] = None,
    num_valid_pages: Optional[int] = None,
    force_begin_blocks: int = 0,
    force_end_blocks: int = 0,
    output: Optional[torch.Tensor] = None,
    output_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select up to ``topk`` (<= 128) FP16 block scores per row with optional forced head/tail windows.

    Args:
        score: Contiguous ``torch.float16`` tensor of shape ``[rows, blocks]`` on CUDA/PPU
            (``blocks <= 65536``; ``-0.0 < +0.0``, NaN canonicalized to ``-inf``).
        topk: Number of block indices to select per row (``1 <= topk <= 128``).
        valid_pages_per_token: Optional contiguous ``int32`` tensor of shape ``[rows]`` counting
            valid score blocks per row.
        num_valid_pages: Optional global upper bound (``capacity`` in ``[0, blocks]``, defaults to
            ``blocks``) on valid score blocks per row. Each row's effective valid block count
            ``nvp`` is ``clamp(valid_pages_per_token[r], 0, capacity)`` if
            ``valid_pages_per_token`` is given, else ``capacity``.
        force_begin_blocks: Number of leading blocks ``[0, force_begin_blocks)`` always selected.
        force_end_blocks: Number of trailing blocks ``[nvp - force_end_blocks, nvp)`` always
            selected (``force_begin_blocks + force_end_blocks <= topk``).
        output: Optional preallocated contiguous ``int32`` buffer of shape ``[rows, topk]`` or
            ``[1, rows, topk]`` (non-overlapping with inputs). Required during CUDA Graph capture.
            When ``None``, a new ``[1, rows, topk]`` ``int32`` tensor is allocated and returned
            after all arguments are validated.
        output_length: Optional contiguous ``int32`` buffer of shape ``[rows]`` or ``[1, rows]``
            receiving ``min(nvp, topk)`` for each row.

    Returns:
        The ``output`` tensor (default shape ``[1, rows, topk]`` when ``output is None``).
        Equal scores break ties by smaller logical block ID. Selected subset rows (``nvp > topk``)
        are ordered by ascending original FP16 score / descending ID ties with the largest
        selected ID placed last for reverse sparse traversal; all-selected rows (``nvp <= topk``)
        keep ascending identity order with ``-1`` padding.
    """
    if not score.is_cuda:
        raise ValueError("score must be a CUDA/PPU tensor")
    if score.dtype != torch.float16:
        raise ValueError("score must be torch.float16")
    if score.dim() != 2 or not score.is_contiguous():
        raise ValueError("score must be contiguous 2D [rows, blocks]")
    blocks = int(score.size(1))
    capacity = blocks if num_valid_pages is None else int(num_valid_pages)
    if output is None:
        with torch.cuda.device(score.device):
            capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            raise ValueError("Pass preallocated output during graph capture")
    return _backend.topk_fp16(
        score,
        int(topk),
        valid_pages_per_token,
        output,
        output_length,
        int(force_begin_blocks),
        int(force_end_blocks),
        capacity,
    )
