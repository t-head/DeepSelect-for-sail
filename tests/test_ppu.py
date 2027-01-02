"""Standard functional, distribution, routing, and stream/CUDAGraph tests for BF16 & FP32 TopK."""

import argparse
from pathlib import Path
import sys

import pytest
import torch

import deep_select
from lib import (
    TestParam,
    assert_readonly,
    check_decode_result,
    check_topk_stream_and_graph,
    current_device,
    make_compact_case,
    make_length_case,
    make_param,
    run_and_check,
)

CORE_KS = (1, 512, 1024, 1231, 2048, 4096)
SPECIAL_DISTS = ("zeros", "positive-subnormals", "negative-subnormals", "signed-zeros-infs", "positive-nan", "negative-nan")

DTYPE_MODES = [
    pytest.param(torch.bfloat16, "fast", marks=pytest.mark.bf16, id="bf16_fast"),
    pytest.param(torch.float32, "fast", marks=pytest.mark.fp32, id="fp32_fast"),
    pytest.param(torch.float32, "increase", marks=pytest.mark.fp32, id="fp32_increase"),
]
FP32_MODES = [
    pytest.param("fast", id="fp32_fast"),
    pytest.param("increase", id="fp32_increase"),
]


@pytest.fixture(scope="module", autouse=True)
def _default_accelerator_device():
    torch.set_default_device(current_device())
    try:
        yield
    finally:
        torch.set_default_device(None)


# ---------------------------------------------------------------------------
# 1. Shared BF16 & FP32 normal-input matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("dtype", "mode"), DTYPE_MODES)
@pytest.mark.parametrize("ki,k", list(enumerate(CORE_KS)), ids=[f"k{k}" for k in CORE_KS])
@pytest.mark.parametrize(
    ("si", "label", "width_fn"),
    [
        pytest.param(0, "short-or-equal", lambda k: max(1, k - 1), id="short"),
        pytest.param(1, "k-plus-one", lambda k: k + 1, marks=pytest.mark.full, id="k_plus_1"),
        pytest.param(2, "init-tail", lambda _k: 8193, marks=pytest.mark.full, id="8193"),
        pytest.param(3, "init-limit", lambda _k: 16384, marks=pytest.mark.full, id="16384"),
        pytest.param(4, "main-tail", lambda _k: 16385, id="16385"),
        pytest.param(5, "main-64k", lambda _k: 65536, marks=pytest.mark.full, id="65536"),
        pytest.param(6, "ring-wrap", lambda _k: 65537, marks=pytest.mark.full, id="65537"),
        pytest.param(7, "ring-wrap-long", lambda _k: 131585, marks=pytest.mark.full, id="131585"),
    ],
)
@torch.inference_mode()
def test_core_shapes(dtype, mode, ki, k, si, label, width_fn) -> None:
    p = make_param(3, width_fn(k), k, dtype=dtype, mode=mode, variant=(ki + si) % 8,
                   offset=bool((ki + si) & 1), seed=890000 + ki * 16 + si)
    run_and_check(p)


@pytest.mark.parametrize(("dtype", "mode"), DTYPE_MODES)
@pytest.mark.parametrize(
    ("ki", "k"),
    [pytest.param(i, k, marks=() if k == 512 else pytest.mark.full, id=f"k{k}") for i, k in enumerate(CORE_KS)],
)
@pytest.mark.parametrize("di,dist", list(enumerate(SPECIAL_DISTS)), ids=list(SPECIAL_DISTS))
@torch.inference_mode()
def test_special_distributions(dtype, mode, ki, k, di, dist) -> None:
    width = 8193 if (ki + di) % 2 == 0 else 16385
    p = make_param(3, width, k, dtype=dtype, mode=mode, variant=(ki + di) % 8,
                   distribution=dist, offset=bool((ki + di) & 1), seed=891000 + ki * 16 + di)
    run_and_check(p)


@pytest.mark.parametrize(("dtype", "mode"), DTYPE_MODES)
@torch.inference_mode()
def test_short_nan_row(dtype, mode) -> None:
    run_and_check(make_param(3, 511, 512, dtype=dtype, mode=mode, distribution="negative-nan", seed=891900))


@pytest.mark.parametrize(("dtype", "mode"), DTYPE_MODES)
@pytest.mark.parametrize(
    ("ki", "k"),
    [pytest.param(i, k, marks=() if k == 1231 else pytest.mark.full, id=f"k{k}") for i, k in enumerate(CORE_KS)],
)
@torch.inference_mode()
def test_explicit_lengths_and_offsets(dtype, mode, ki, k) -> None:
    p = make_param(5, 16385, k, dtype=dtype, mode=mode, variant=4 | (ki % 4), end=True, offset=True, seed=892000 + ki)
    run_and_check(p, make_length_case(p))


@pytest.mark.parametrize(("dtype", "mode"), DTYPE_MODES)
@pytest.mark.parametrize(("batch", "width"), [(273, 1025), (274, 2048), (273, 2049), (274, 3071), (274, 3073)])
@pytest.mark.parametrize(
    "dist",
    [
        pytest.param("normal", id="normal"),
        pytest.param("signed-zeros-infs", marks=pytest.mark.full, id="signed_zeros_infs"),
        pytest.param("positive-subnormals", marks=pytest.mark.full, id="pos_subnorm"),
        pytest.param("negative-nan", marks=pytest.mark.full, id="neg_nan"),
    ],
)
@torch.inference_mode()
def test_ragged_short_k512(dtype, mode, batch, width, dist) -> None:
    p = make_param(batch, width, 512, dtype=dtype, mode=mode, distribution=dist, end=True, offset=True, seed=892500 + width)
    run_and_check(p)


@pytest.mark.full
@pytest.mark.parametrize(("dtype", "mode"), DTYPE_MODES)
@pytest.mark.parametrize(
    ("batch", "width", "k", "variant", "dist", "end", "offset"),
    [
        # Output options sweep (width 8193 / 16385, variants 0..7)
        *[(3, w, 1024, v, "normal", v % 3 == 0, True) for w in (8193, 16385) for v in range(8)],
        # Long rows, maximum width, occ2
        (1, 524288, 512, 7, "normal", False, True),
        (1, 524288, 1024, 7, "normal", False, True),
        (6, 524288, 512, 0, "normal", False, False),
        (6, 524288, 1024, 0, "normal", False, False),
        (1, (1 << 23) - 1, 512, 7, "normal", False, False),
        (1, (1 << 23) - 1, 4096, 7, "normal", False, False),
        (257, 8193, 512, 7, "normal", False, True),
        (257, 16385, 512, 0, "normal", False, False),
        (257, 8193, 1024, 7, "normal", False, True),
        (257, 16385, 1024, 0, "normal", False, False),
        # Ragged wide, persistent, latency, decode, capacity, fitted geometry
        (16, 65536, 512, 0, "negative-nan", True, True),
        (17, 65537, 512, 0, "signed-zeros-infs", True, True),
        (128, 131071, 512, 0, "negative-subnormals", True, True),
        (1025, 65536, 512, 0, "normal", True, True),
        (1025, 19137, 512, 0, "zeros", True, True),
        (2048, 4097, 512, 0, "normal", True, True),
        (2049, 8192, 512, 0, "negative-nan", True, True),
        (16, 131072, 512, 0, "signed-zeros-infs", True, True),
        (8201, 8189, 512, 0, "negative-nan", True, True),
        (2048, 8193, 512, 0, "normal", True, True),
        (4097, 65536, 512, 0, "normal", True, True),
        (128, 4097, 512, 0, "negative-nan", True, True),
        (65, 16384, 512, 0, "normal", True, True),
        (4096, 65537, 512, 0, "positive-subnormals", True, True),
        (4096, 131072, 512, 0, "signed-zeros-infs", True, True),
        (48, 65536, 512, 0, "negative-nan", True, True),
        (32, 32768, 512, 0, "signed-zeros-infs", True, True),
        (32, 191433, 512, 0, "negative-subnormals", True, True),
        (128, 262144, 512, 0, "normal", True, True),
        (129, 131073, 512, 0, "negative-nan", True, True),
        (64, 12288, 512, 0, "signed-zeros-infs", True, True),
        (513, 16385, 512, 0, "zeros", True, True),
        (1023, 32768, 512, 0, "negative-nan", True, True),
    ],
)
@torch.inference_mode()
def test_full_extended_matrix(dtype, mode, batch, width, k, variant, dist, end, offset) -> None:
    p = make_param(batch, width, k, dtype=dtype, mode=mode, variant=variant,
                   distribution=dist, end=end, offset=offset, seed=893000 + batch + width + k)
    run_and_check(p)


# ---------------------------------------------------------------------------
# 2. BF16 specialized routes
# ---------------------------------------------------------------------------

@pytest.mark.bf16
@pytest.mark.parametrize(
    ("batch", "width", "k", "variant", "end", "offset"),
    [
        pytest.param(1, 524288, 512, 7, False, True, id="long_row_512k"),
        pytest.param(6, 32767, 512, 0, True, True, id="ragged_wide"),
        pytest.param(8192, 4097, 512, 0, True, True, id="short_persistent"),
        pytest.param(4096, 16385, 512, 0, True, True, id="packed_persistent"),
        pytest.param(1, 32769, 512, 0, True, True, id="group_sampled"),
        pytest.param(8, 27131, 512, 0, True, True, id="wide_exact"),
        pytest.param(1024, 32768, 512, 0, False, True, id="k512_persistent_noend"),
        pytest.param(160, 12288, 512, 0, True, True, id="k512_narrow_short"),
        pytest.param(1024, 13312, 2048, 0, True, True, id="k2048_mid_persistent"),
        pytest.param(128, 12288, 2048, 0, True, True, id="k2048_narrow_short"),
        pytest.param(128, 16384, 2048, 4, False, True, marks=pytest.mark.full, id="k2048_high_batch_val"),
        pytest.param(128, 65536, 2048, 5, True, True, marks=pytest.mark.full, id="k2048_high_batch_si"),
        pytest.param(("coop", 1), 524288, 1024, 0, True, False, marks=pytest.mark.full, id="coop_boundary"),
    ],
)
@torch.inference_mode()
def test_bf16_routes(batch, width, k, variant, end, offset) -> None:
    p = make_param(batch, width, k, dtype=torch.bfloat16, mode="fast",
                   variant=variant, end=end, offset=offset, seed=894000 + width + k)
    run_and_check(p)


@pytest.mark.bf16
@pytest.mark.parametrize(
    ("k", "batch", "width"),
    [
        pytest.param(1024, ("sm", 8), 16385, id="k1024_16385"),
        pytest.param(513, ("sm_minus", 8), 65536, marks=pytest.mark.full, id="k513_below_thr"),
        pytest.param(513, ("sm", 8), 16384, marks=pytest.mark.full, id="k513_16384"),
        pytest.param(513, ("sm", 8), 65537, marks=pytest.mark.full, id="k513_65537"),
        pytest.param(1024, ("sm", 8), 65536, marks=pytest.mark.full, id="k1024_65536"),
    ],
)
@torch.inference_mode()
def test_bf16_compact_boundary(k, batch, width) -> None:
    p = make_param(batch, width, k, dtype=torch.bfloat16, mode="fast", end=True, offset=True, seed=894500 + width + k)
    run_and_check(p, make_compact_case(p))


# ---------------------------------------------------------------------------
# 3. FP32 Indexer, Sampler, Public, and Decode normal routes
# ---------------------------------------------------------------------------

@pytest.mark.fp32
@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(
    ("batch", "width", "k", "dist"),
    [
        pytest.param(8, 512, 512, "normal", id="k512_short_pass"),
        pytest.param(("sm", 8), 8320, 512, "normal", id="k512_stream_band"),
        pytest.param(("sm", 4), 32768, 512, "narrow-mantissa", id="k512_stream_overflow"),
        pytest.param(("sm", 1), 131072, 1024, "normal", id="k1024_split"),
        pytest.param(("sm", 4), 65536, 1024, "normal", marks=pytest.mark.full, id="k1024_wide_stream"),
        pytest.param(4, 4096, 2048, "normal", id="k2048_low_narrow"),
        pytest.param(4, 14336, 2048, "normal", id="k2048_low_medium"),
        pytest.param(("sm", 8), 8192, 2048, "normal", id="k2048_high_narrow"),
        pytest.param(4, 65536, 2048, "normal", id="k2048_split"),
        pytest.param(("sm", 4), 49152, 2048, "normal", id="k2048_midwidth_stream"),
        pytest.param(("sm", 4), 49152, 2048, "narrow-mantissa", id="k2048_midwidth_overflow"),
        pytest.param(("sm", 7), 14336, 2048, "normal", marks=pytest.mark.full, id="k2048_stream_band"),
        pytest.param(2, 524288, 2048, "normal", id="k2048_coop_split"),
        pytest.param(2, 524288, 2048, "narrow-mantissa", id="k2048_coop_split_narrow"),
        pytest.param(("sm", 2), 131072, 2048, "normal", id="k2048_coop_fused"),
        pytest.param(("sm", 2), 262144, 2048, "normal", marks=pytest.mark.full, id="k2048_coop_fused_wide"),
    ],
)
@torch.inference_mode()
def test_fp32_indexer_routes(mode, batch, width, k, dist) -> None:
    p = make_param(batch, width, k, dtype=torch.float32, mode=mode, distribution=dist,
                   end=True, offset=True, seed=895000 + width + k)
    run_and_check(p)


@pytest.mark.fp32
@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(
    ("batch", "width", "k", "variant", "dist"),
    [
        pytest.param(32, 129280, 1024, 4, "normal", id="wide_normal"),
        pytest.param(32, 129280, 1024, 4, "quantized-normal", id="wide_quantized"),
        pytest.param(32, 129280, 1024, 4, "sparse-ones", id="wide_sparse"),
        pytest.param(32, 129280, 1024, 4, "negative-subnormals", id="wide_neg_subnorm"),
        pytest.param(32, 129280, 1024, 6, "zeros", marks=pytest.mark.full, id="wide_zeros"),
        pytest.param(32, 65792, 512, 6, "signed-zeros-infs", marks=pytest.mark.full, id="wide_signed_zeros"),
        pytest.param(16, 65536, 1, 4, "normal", id="small_warp_k1"),
        pytest.param(32, 65536, 5, 4, "signed-zeros-infs", id="small_warp_k5"),
        pytest.param(128, 65536, 16, 6, "quantized-normal", id="small_warp_k16"),
        pytest.param(16, 129280, 1024, 4, "quantized-normal", id="bucket_k1024"),
        pytest.param(4, 65536, 2048, 4, "quantized-normal", id="bucket_k2048"),
        pytest.param(4, 131072, 4096, 6, "sparse-ones", id="bucket_k4096"),
        pytest.param(("sm", 2), 8192, 512, 4, "normal", id="public_short_tile"),
        pytest.param(4, 65536, 512, 4, "ascending", id="public_split_merge_asc"),
    ],
)
@torch.inference_mode()
def test_fp32_sampler_and_public_routes(mode, batch, width, k, variant, dist) -> None:
    p = make_param(batch, width, k, dtype=torch.float32, mode=mode, variant=variant,
                   distribution=dist, offset=True, seed=896000 + width + k)
    run_and_check(p)


@pytest.mark.fp32
@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(
    ("k", "n", "next_n"),
    [
        (512, 512, 2),
        (512, 4096, 2),
        (1024, 4096, 2),
        (2048, 4096, 2),
        (512, 65536, 2),
        (1024, 65536, 2),
        (2048, 65536, 2),
        (512, 4096, 4),
        (2048, 65536, 4),
        (2048, 524288, 2),
    ],
)
@torch.inference_mode()
def test_fp32_decode_mtp(mode, k, n, next_n) -> None:
    if n == k:
        scores = torch.randn((4, n), dtype=torch.float32)
        scores[0, 0] = torch.nan
        seq = torch.tensor([2, n], dtype=torch.int32)
    elif next_n == 4:
        scores = torch.randn((16, n), dtype=torch.float32)
        scores[:, ::64] = 4.0
        seq = torch.tensor([2, k, k + 2, n + 100], dtype=torch.int32)
    elif n == 524288:
        scores = torch.randn((4, n), dtype=torch.float32)
        scores[:, 128:4096:2] = 6.0
        seq = torch.tensor([k, n], dtype=torch.int32)
    else:
        scores = torch.zeros((6, n), dtype=torch.float32)
        scores[:, -3:] = 1.0
        seq = torch.tensor([k, k + 1, n], dtype=torch.int32)

    with assert_readonly(logits=scores, seq_lens=seq):
        out = deep_select.topk_decode(scores, seq, k, next_n, mode=mode)
    check_decode_result(scores, seq, k, next_n, out, idx_oob_fill_value=-1, mode=mode)


@pytest.mark.fp32
@pytest.mark.parametrize("mode", FP32_MODES)
@torch.inference_mode()
def test_fp32_decode_high_batch_signed_zero(mode) -> None:
    gen = torch.Generator(device="cpu").manual_seed(100)
    rows = torch.randint(-4, 5, (160, 4097), generator=gen, device="cpu").float()
    rows[:, 1::5] = -0.0
    rows[:, 3::17] = 0.0
    rows[::2, -1] = -torch.inf
    scores = torch.full((160, 32768), -torch.inf, dtype=torch.float32)
    scores[:, :4097] = rows.to(scores.device)
    seq = torch.full((80,), 4097, dtype=torch.int32)
    out = deep_select.topk_decode(scores, seq, 2048, 2, mode=mode)
    check_decode_result(scores, seq, 2048, 2, out, idx_oob_fill_value=-1, mode=mode)


# ---------------------------------------------------------------------------
# 4. Non-default stream & CUDAGraph capture/replay
# ---------------------------------------------------------------------------

@pytest.mark.stream
@pytest.mark.bf16
@pytest.mark.parametrize("return_value", [False, True])
def test_stream_bf16_topk(return_value) -> None:
    check_topk_stream_and_graph(
        TestParam(128, 16384, 512, 290, dtype=torch.bfloat16, return_value=return_value,
                  enable_end_position=True, enable_output_idx_offset=True, mode="fast")
    )


@pytest.mark.stream
@pytest.mark.fp32
@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(
    ("batch", "width", "k", "seed", "rv", "end", "sv"),
    [
        pytest.param(128, 16384, 512, 290, False, True, False, id="indexer_16k"),
        pytest.param(128, 16384, 512, 290, True, True, False, id="public_16k"),
        pytest.param(32, 129280, 1024, 291, True, False, False, id="sampler_unsorted"),
        pytest.param(32, 129280, 1024, 292, True, False, True, id="sampler_sorted"),
    ],
)
def test_stream_fp32_topk(mode, batch, width, k, seed, rv, end, sv) -> None:
    check_topk_stream_and_graph(
        TestParam(batch, width, k, seed, dtype=torch.float32, return_value=rv,
                  enable_end_position=end, enable_output_idx_offset=True, sorted_value=sv, mode=mode)
    )


@pytest.mark.stream
@pytest.mark.fp32
@pytest.mark.parametrize("mode", FP32_MODES)
@pytest.mark.parametrize(("batch", "n", "k"), [(2, 1024, 512), (32, 131072, 1024), (2, 4096, 2048)])
@torch.inference_mode()
def test_stream_fp32_decode_graph(mode, batch, n, k) -> None:
    device_module = torch.get_device_module(current_device())
    stream = device_module.Stream()
    k_tensor, nn_cpu = torch.tensor(k, device="cpu"), torch.tensor(2, device="cpu")
    with device_module.stream(stream):
        scores = torch.arange(n, dtype=torch.float32).repeat(batch, 1)
        scores[::2, :-3] = 0.0
        seq = torch.full((batch // 2,), n, dtype=torch.int32)
        out = deep_select.topk_decode(scores, seq, k, 2, mode=mode)
        graph = device_module.CUDAGraph()
        with device_module.graph(graph, stream=stream):
            deep_select.topk_decode(scores, seq, k_tensor, nn_cpu, output_idx=out, mode=mode)
        for length in (3, k, k + 1, n, -2147483648):
            seq.fill_(length)
            out.fill_(-2)
            graph.replay()
            check_decode_result(scores, seq, k, 2, out, idx_oob_fill_value=-1, mode=mode)
    stream.synchronize()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepSelect PPU BF16 and FP32 normal-input test suite")
    parser.add_argument("--quick", action="store_true", help="Run the fast CI subset")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--mode", choices=["fast", "increase"], default="fast")
    parser.add_argument("--stream-only", action="store_true", help="Run only non-default stream and CUDAGraph checks")
    args, extra = parser.parse_known_args(argv)
    if args.mode == "increase" and args.dtype != "fp32":
        parser.error("--mode increase requires --dtype fp32")

    marks = [args.dtype, "stream" if args.stream_only else "not stream"]
    if args.quick and not args.stream_only:
        marks.append("not full")
    pytest_args = [
        str(Path(__file__).resolve()), "-p", "no:cacheprovider",
        "-o", "markers=bf16\nfp32\nfull\nstream\noom",
        "-m", " and ".join(marks),
    ]
    if args.dtype == "fp32":
        pytest_args.extend(["-k", f"fp32_{args.mode}"])
    pytest_args.extend(extra)
    return int(pytest.main(pytest_args))


def build_cases(quick: bool = False, dtype: torch.dtype = torch.bfloat16, mode: str = "fast"):
    return (quick, "fp32" if dtype == torch.float32 else "bf16", mode)


def run_cases(spec, run_to_finish: bool = False) -> int:
    quick, dtype_name, mode = spec
    argv = ["--dtype", dtype_name, "--mode", mode]
    if quick:
        argv.append("--quick")
    if not run_to_finish:
        argv.append("-x")
    return main(argv)


if __name__ == "__main__":
    sys.exit(main())
