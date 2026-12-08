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


FP32_PUBLIC = Path("csrc/ppu_kernels/v3_fp32/topk_select_public.cu")


def fp32_source_files():
    return [
        "csrc/ppu_kernels/v3_fp32/indexer/indexer.cu",
        "csrc/ppu_kernels/v3_fp32/sampler/sampler.cu",
        str(FP32_PUBLIC),
    ]


def generate_fp32(root):
    instances = "\n".join(
        f"template bool {planner}<int{bits}_t>(KernelSequence&, const TopkSelectArgs&, "
        "const ArchPolicy&);"
        for planner in ("plan_public_row_ctas", "plan_public_short_tile")
        for bits in (32, 64)
    )
    source = (
        '#include "topk_select_public.cuh"\n\n'
        "namespace topk_select_fp32 {\n\n"
        f"{instances}\n\n"
        "}  // namespace topk_select_fp32\n"
    )
    path = root / FP32_PUBLIC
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
