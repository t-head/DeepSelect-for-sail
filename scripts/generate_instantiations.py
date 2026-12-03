from itertools import product
from pathlib import Path


DIRECTORY = Path("csrc/ppu_kernels/v3/instantiations")


def configurations():
    for bits, sorted_index, return_value, max_topk in product((32, 64), (0, 1), (0, 1), (512, 1024, 4096)):
        name = f"bf16_i{bits}_si{sorted_index}_rv{return_value}_k{max_topk}.cu"
        yield DIRECTORY / name, bits, sorted_index, return_value, max_topk


def source_files():
    expected = {path for path, *_ in configurations()}
    found = set(DIRECTORY.glob("*.cu"))
    if expected != found:
        missing = ", ".join(p.name for p in sorted(expected - found))
        extra = ", ".join(p.name for p in sorted(found - expected))
        raise RuntimeError(f"Invalid BF16 TopK sources (missing: {missing or 'none'}, unexpected: {extra or 'none'})")
    return ["csrc/ppu_kernels/v3/paged_topk.cu", *map(str, sorted(expected))]


FP32_DIRECTORY = Path("csrc/ppu_kernels/v3_fp32/instantiations")


def fp32_configurations():
    modes = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 1))
    for bits, mode, k in product((32, 64), modes, (512, 1024, 4096)):
        sv, si, rv = mode
        threads, elements = (256, 4096) if k == 4096 else (512, 8192)
        name = (f"value_fp32_outidx_i{bits}_sv{sv}_si{si}_rv{rv}_maxtopk_{k}"
                f"_numthreads_{threads}_occupancy_1_b_{elements}_b2_4096_load_3.cu")
        yield FP32_DIRECTORY / name, bits, sv, si, rv, k, threads, elements


def fp32_source_files():
    expected = {path for path, *_ in fp32_configurations()}
    found = set(FP32_DIRECTORY.glob("*.cu"))
    if expected != found:
        raise RuntimeError(f"Invalid FP32 TopK sources: missing={sorted(expected-found)}, unexpected={sorted(found-expected)}")
    return [
        "csrc/ppu_kernels/v3_fp32/general_topk.cu",
        "csrc/ppu_kernels/v3_fp32/value_buckets.cu",
        "csrc/ppu_kernels/v3_fp32/topk_pivot.cu",
        "csrc/ppu_kernels/v3_fp32/small_topk.cu",
        *[str(path) for path in sorted(expected)],
    ]


def generate_fp32(root):
    directory = root / FP32_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    for relative, bits, sv, si, rv, k, threads, elements in fp32_configurations():
        flags = ", ".join("true" if flag else "false" for flag in (sv, si, rv))
        source = f'''#include "../topk_select.cuh"

namespace topk_select_fp32 {{

template
void launch_row_ctas<
    TopkSelectConfig<float, int{bits}_t, {flags}, {k}, {threads}, 1, {elements}, 4096, 3, 512>
>(const TopkSelectArgs &args);

}}   // topk_select_fp32
'''
        path = root / relative
        if not path.exists() or path.read_text() != source:
            path.write_text(source)


def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    stale = set(directory.glob("bf16_i*_si*_rv*_k*.cu"))
    for relative, bits, sorted_index, return_value, max_topk in configurations():
        path = root / relative
        si = "true" if sorted_index else "false"
        rv = "true" if return_value else "false"
        source = f"""#include "../topk_select.cuh"

namespace topk_select_bf16_normal {{

template void run_topk_select_kernel<Config{max_topk}<int{bits}_t, {si}, {rv}>>(const TopkSelectArgs &, bool);

}}
"""
        if not path.exists() or path.read_text() != source:
            path.write_text(source)
        stale.discard(path)
    for path in stale:
        path.unlink()
    generate_fp32(root)


if __name__ == "__main__":
    main()
