#include "ppu_kernels/v3_fp16/topk_fp16.h"
#include "ppu_kernels/v3_fp16/topk_fp16.cuh"

namespace topk_select_fp16 {

namespace {

template <uint32_t MaxTopK>
hggcError_t dispatch_topk_fp16(const TopkFp16Args& args) {
    const uint16_t* score = static_cast<const uint16_t*>(args.score);
    const uint32_t rows = args.rows;
    const uint32_t blocks = args.blocks;
    const uint32_t cap = args.valid_capacity;
    const uint32_t fix_grid = rows < 256u ? rows : 256u;

    // General, distribution-agnostic, cliff-free dispatch for Zhenwu 810E / Zhenwu M890:
    // 1. Short rows (cap <= 256): direct 1-warp in-register bitonic sort (0 sampling, 0 fixup).
    // 2. Small-medium rows (256 < cap <= 1016):
    //    - MaxTopK <= 64 && rows > 128: 64t x 2-uint4 128-slot 2-barrier single-launch exact!
    //    - Otherwise:                   128t x 1-uint4 256-slot single-launch exact!
    // 3. Medium rows (1016 < cap <= 3064):
    //    - MaxTopK <= 64 && rows <= 1024: 128t x 3-uint4 pigeonhole single-launch exact (0 fixup!).
    //    - rows <= 256 (MaxTopK == 128):  256t union-SMEM single-launch decode kernel (0 fixup!).
    //    - 256 < rows <= 1024:            64t (2-warp) 1-pass sampled + persistent fixup.
    //    - rows > 1024:                   32t 1-warp zero-sync 1-pass sampled + persistent fixup.
    // 4. Long rows (cap > 3064): geometric warp ladder keeping SMs saturated smoothly with zero cliff:
    //    - rows <= 256:        256t union-SMEM single-launch decode kernel (0 fixup launch overhead!)
    //    - 256 < rows <= 512:  128t (4 warps/CTA, 256 samples) + persistent fixup
    //    - 512 < rows <= 1024: 64t  (2 warps/CTA, 128 samples) + persistent fixup
    //    - rows > 1024:        32t  1-warp zero-sync (1 warp/CTA, 128 samples) + persistent fixup
    if (cap <= 256u) {
        topk_fp16_short_1warp_kernel<MaxTopK><<<rows, 32, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
    } else if (cap <= 1016u) {
        if constexpr (MaxTopK <= 64u) {
            if (rows > 128u) {
                topk_fp16_regcache_kernel<MaxTopK, 64, 2><<<rows, 64, 0, args.stream>>>(
                    score, args.output, args.valid, args.output_length,
                    rows, blocks, args.topk, args.force_begin, args.force_end, cap);
                return hggcGetLastError();
            }
        }
        topk_fp16_regcache_kernel<MaxTopK, 128, 1><<<rows, 128, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
    } else if (cap <= 3064u) {
        if constexpr (MaxTopK <= 64u) {
            if (rows <= 1024u) {
                topk_fp16_regcache_kernel<MaxTopK, 128, 3><<<rows, 128, 0, args.stream>>>(
                    score, args.output, args.valid, args.output_length,
                    rows, blocks, args.topk, args.force_begin, args.force_end, cap);
                return hggcGetLastError();
            }
        } else if (rows <= 256u) {
            topk_fp16_decode_single_kernel<MaxTopK, 4><<<rows, 256, 0, args.stream>>>(
                score, args.output, args.valid, args.output_length,
                rows, blocks, args.topk, args.force_begin, args.force_end, cap);
            return hggcGetLastError();
        }

        if (rows <= 1024u) {
            topk_fp16_sampled_kernel<MaxTopK, 64, 4, 128><<<rows, 64, 0, args.stream>>>(
                score, args.output, args.valid, args.output_length,
                rows, blocks, args.topk, args.force_begin, args.force_end, cap);
        } else {
            topk_fp16_1warp_kernel<MaxTopK, 4><<<rows, 32, 0, args.stream>>>(
                score, args.output, args.valid, args.output_length,
                rows, blocks, args.topk, args.force_begin, args.force_end, cap);
        }
        topk_fp16_persistent_fixup_kernel<MaxTopK, 128><<<fix_grid, 128, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
    } else if (rows <= 256u) {
        topk_fp16_decode_single_kernel<MaxTopK, 4><<<rows, 256, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
    } else if (rows <= 512u) {
        topk_fp16_sampled_kernel<MaxTopK, 128, 4, 256><<<rows, 128, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
        topk_fp16_persistent_fixup_kernel<MaxTopK, 128><<<fix_grid, 128, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
    } else if (rows <= 1024u) {
        topk_fp16_sampled_kernel<MaxTopK, 64, 4, 128><<<rows, 64, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
        topk_fp16_persistent_fixup_kernel<MaxTopK, 128><<<fix_grid, 128, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
    } else {
        topk_fp16_1warp_kernel<MaxTopK, 4><<<rows, 32, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
        topk_fp16_persistent_fixup_kernel<MaxTopK, 128><<<fix_grid, 128, 0, args.stream>>>(
            score, args.output, args.valid, args.output_length,
            rows, blocks, args.topk, args.force_begin, args.force_end, cap);
    }
    return hggcGetLastError();
}

}  // namespace

hggcError_t run_topk_fp16(const TopkFp16Args& args) {
    if (args.rows == 0) return hggcSuccess;
    if (args.valid_capacity <= args.topk) {
        const uint32_t threads = args.topk <= 32 ? 32u : (args.topk <= 64 ? 64u : 128u);
        topk_fp16_identity_kernel<<<args.rows, threads, 0, args.stream>>>(
            args.output, args.valid, args.output_length,
            args.rows, args.blocks, args.topk, args.valid_capacity);
        return hggcGetLastError();
    }
    if (args.topk <= 32) return dispatch_topk_fp16<32>(args);
    if (args.topk <= 64) return dispatch_topk_fp16<64>(args);
    return dispatch_topk_fp16<128>(args);
}

}  // namespace topk_select_fp16
