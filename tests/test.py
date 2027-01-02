import argparse
from statistics import mean
import sys
import time

import torch

from lib import TestParam, call_topk, check_result, generate_testcase
from test_ppu import build_cases, run_cases


def measure_topk(fn, repeats, flush_l2, kernel_name):
    # Match the released cold-cache benchmark's 8 GB write before each call.
    cache = torch.empty(2_000_000_000, dtype=torch.int32, device=torch.accelerator.current_accelerator()) if flush_l2 else None

    def run():
        for _ in range(repeats):
            if cache is not None:
                cache.zero_()
            fn()
        torch.accelerator.synchronize()

    run()
    device_type = torch.accelerator.current_accelerator().type.upper()
    activity = getattr(torch.profiler.ProfilerActivity, device_type)
    with torch.profiler.profile(activities=[activity]) as prof:
        run()

    event_type = getattr(torch.autograd.DeviceType, device_type)
    kernels = sorted((e for e in prof.events() if e.device_type == event_type and kernel_name in e.name),
                     key=lambda e: e.time_range.start)
    if not kernels or len(kernels) % repeats:
        raise RuntimeError(f"Expected the same TopK kernels in each of {repeats} calls, found {len(kernels)}")
    # A call may launch several kernels; as upstream, time it from the first start to the last end.
    per_call = len(kernels) // repeats
    calls = [kernels[i:i + per_call] for i in range(0, len(kernels), per_call)]
    return mean(max(e.time_range.end for e in c) - min(e.time_range.start for e in c) for c in calls)


@torch.inference_mode()
def benchmark(param, repeats, flush_l2):
    data = generate_testcase(param)
    result = call_topk(param, data)
    check_result(param, data, result)
    output_idx = result[1]

    def run():
        return call_topk(param, data, output_idx)

    kernel_name = "topk_select_fp32::" if param.dtype == torch.float32 else "topk_select_bf16_normal::topk_"
    return measure_topk(run, repeats, flush_l2, kernel_name)


def main():
    parser = argparse.ArgumentParser(description="Zhenwu PPU's BF16 and FP32 TopK benchmark")
    parser.add_argument("--perf-only", action="store_true", help="Skip the correctness suite before timing")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--mode", choices=["fast", "increase"], default="fast")
    parser.add_argument("--shape", nargs=3, type=int, metavar=("B", "N", "K"))
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--steady", action="store_true", help="Reuse the input without flushing L2")
    parser.add_argument("-nc", "--no-cooldown", action="store_true")
    parser.add_argument("-rf", "--run-to-finish", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.shape and (min(args.shape) < 1 or args.shape[2] > 4096):
        parser.error("--shape requires positive B and N, and K between 1 and 4096")
    if args.mode == "increase" and args.dtype != "fp32":
        parser.error("--mode increase requires --dtype fp32")

    torch.set_default_device(torch.accelerator.current_accelerator())
    fp32 = args.dtype == "fp32"
    failed = False
    if not args.perf_only:
        failed = bool(run_cases(build_cases(dtype=torch.float32 if fp32 else torch.bfloat16, mode=args.mode), args.run_to_finish))
        if failed and not args.run_to_finish:
            return 1

    if args.shape:
        shapes = [args.shape]
    elif fp32:
        # Upstream's sampler workload.
        shapes = [(batch, 129280, 512) for batch in (6, 256, 512, 768, 4096)]
    else:
        shapes = (
            (batch, width, k)
            for k in (512, 1024)
            for batch in (6, 256, 512, 768, 4096)
            for width in (256, 1024, 4096, 16384, 65536, 131072, 262144, 524288, 1048576)
        )
    for seed, (batch, width, k) in enumerate(shapes):
        if seed and not args.no_cooldown:
            time.sleep(0.2)
        try:
            param = (TestParam(batch, width, k, seed, return_value=True, dtype=torch.float32,
                               out_idx_dtype=torch.int64, sorted_value=True, mode=args.mode)
                     if fp32 else TestParam(batch, width, k, seed, mode=args.mode))
            us = benchmark(param, args.repeat, not args.steady)
            print(f"B={batch} N={width} K={k}  {us:.3f} us", flush=True)
        except Exception as exc:
            print(f"FAIL B={batch} N={width} K={k}: {exc}", file=sys.stderr)
            if not args.run_to_finish:
                raise
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
