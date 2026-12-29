#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "kerutils/supplemental/torch_tensors.h"
#include "ppu_kernels/v3/topk_select.h"
#include "ppu_kernels/v3_fp16/topk_fp16.h"
#include "ppu_kernels/v3_fp32/topk_select.h"
#include "structs.h"

using topk_arch::PpuTarget;

static std::optional<PpuTarget> runtime_ppu_target(const hggcDeviceProp& properties) {
    if (properties.major == 8 && properties.minor == 0)
        return PpuTarget::Ppu10;
    if (properties.major == 8 && properties.minor == 9)
        return PpuTarget::Ppu15;
    return std::nullopt;
}

struct ValidatedPpu {
    hggcDeviceProp properties;
    topk_arch::ArchPolicy policy;

    void configure(TopkSelectArgs& args) const {
        args.shared_memory_size_per_sm = properties.sharedMemPerBlockOptin;
        args.num_sms = policy.sched_units;
        args.bf16 = policy.bf16;
    }
};

static thread_local std::vector<std::optional<ValidatedPpu>> device_cache;

static const ValidatedPpu& validated_ppu(int device) {
    TORCH_CHECK(device >= 0, "Invalid PPU device");
    if (size_t(device) >= device_cache.size()) device_cache.resize(size_t(device) + 1);
    auto& cached = device_cache[device];
    if (cached) return *cached;
    hggcDeviceProp properties{};
    const auto status = hggcGetDeviceProperties(&properties, device);
    TORCH_CHECK(status == hggcSuccess, hggcGetErrorString(status));
    const auto target = runtime_ppu_target(properties);
    TORCH_CHECK(target.has_value(), "DeepSelect PPU: unsupported architecture for device ", device,
                " (compatibility capability ", properties.major, ".", properties.minor,
                "); supported architecture codes are ",
                static_cast<uint32_t>(PpuTarget::Ppu10), " and ",
                static_cast<uint32_t>(PpuTarget::Ppu15));
    auto policy = topk_arch::make_arch_policy(*target, properties.multiProcessorCount,
                                              properties.sharedMemPerBlockOptin,
                                              properties.maxThreadsPerMultiProcessor);
    topk_select_fp32::validate_arch_policy(policy);
    return cached.emplace(ValidatedPpu{properties, policy});
}

template<typename OutIdxT, bool SortedIndex, bool ReturnValue>
static void launch_topk(const TopkSelectArgs &args, bool single_wave) {
    using namespace topk_select_bf16_normal;
    if (args.topk <= 512) {
        run_topk_select_kernel<Config512<OutIdxT, SortedIndex, ReturnValue>>(args, single_wave);
    } else if (args.topk <= 1024) {
        run_topk_select_kernel<Config1024<OutIdxT, SortedIndex, ReturnValue>>(args, single_wave);
    } else {
        run_topk_select_kernel<Config4096<OutIdxT, SortedIndex, ReturnValue>>(args, single_wave);
    }
}

template<typename OutIdxT>
static void dispatch_topk(const TopkSelectArgs &args, bool single_wave) {
    if (args.sorted_index) {
        if (args.return_value) launch_topk<OutIdxT, true, true>(args, single_wave);
        else                   launch_topk<OutIdxT, true, false>(args, single_wave);
    } else {
        if (args.return_value) launch_topk<OutIdxT, false, true>(args, single_wave);
        else                   launch_topk<OutIdxT, false, false>(args, single_wave);
    }
}

static bool wants_workspace(const TopkSelectArgs& args, bool paged, at::ScalarType index_type) {
    if (paged)
        return args.batch_size <= args.bf16.paged_coop_row_limit && args.vocab_size >= 524288 &&
               topk_select_bf16_normal::can_use_paged_k512(args);
    const bool ragged_k1024 = args.topk > 512 && index_type == at::kInt &&
                              !args.sorted_index && !args.return_value && args.end_ptr;
    const auto rows = ragged_k1024 ? topk_arch::Bf16ArchPolicy::k1024_coop_row_limit(args.num_sms)
                                   : PPU_TOPK_MAX_SPLIT_BATCH;
    return args.batch_size <= rows && args.vocab_size > 131072 && args.topk <= 1024;
}

static torch::Tensor allocate_cooperative_workspace(const torch::Tensor &input, TopkSelectArgs &args) {
    torch::Tensor workspace;
    try {
        workspace = torch::empty({args.batch_size, PPU_TOPK_SPLIT_COUNT, PPU_TOPK_SPLIT_WORKSPACE_SLOTS},
                                 input.options().dtype(at::kInt));
    } catch (const c10::OutOfMemoryError&) {
        args.ppu_workspace = nullptr;
        return {};
    }
    args.ppu_workspace = workspace.data_ptr();
    return workspace;
}

struct TensorRows {
    uintptr_t first;
    uint64_t count;
    uint64_t stride;
    uint64_t bytes;

    explicit TensorRows(const torch::Tensor &tensor)
        : first(reinterpret_cast<uintptr_t>(tensor.data_ptr())),
          count(tensor.dim() == 1 ? 1 : tensor.size(0)),
          stride(tensor.dim() == 1 ? 0 : tensor.stride(0) * tensor.element_size()),
          bytes(tensor.size(-1) * tensor.element_size()) {
        if (count && stride <= bytes) {
            bytes += (count - 1) * stride;
            count = 1;
        }
    }

    explicit TensorRows(const c10::optional<torch::Tensor> &tensor)
        : TensorRows(tensor ? TensorRows(*tensor) : TensorRows()) {}

    bool overlaps(const TensorRows &other) const {
        if (!count || !other.count || !bytes || !other.bytes) return false;
        if (first + (count - 1) * stride + bytes <= other.first ||
            other.first + (other.count - 1) * other.stride + other.bytes <= first) return false;

        // A single allocation can contain disjoint views in its row padding.
        uintptr_t a = first, b = other.first;
        for (uint64_t i = 0, j = 0; i < count && j < other.count;) {
            if (a + bytes <= b) {
                ++i;
                a += stride;
            } else if (b + other.bytes <= a) {
                ++j;
                b += other.stride;
            } else {
                return true;
            }
        }
        return false;
    }

private:
    TensorRows() : first(0), count(0), stride(0), bytes(0) {}
};

static void dispatch_fp32(TopkSelectArgs args, const torch::Tensor &input,
                          const c10::optional<torch::Tensor> &end,
                          const c10::optional<torch::Tensor> &offset,
                          const c10::optional<torch::Tensor> &output_value,
                          torch::Tensor &output_index, const topk_select_fp32::ArchPolicy& policy) {
    const TensorRows scores(input), lengths(end), offsets(offset);
    const TensorRows indices(output_index), values(output_value);
    auto stage_output = [&](const torch::Tensor &out, const TensorRows &rows,
                            void *&ptr, uint64_t &stride) -> torch::Tensor {
        if (!rows.overlaps(scores) && !rows.overlaps(lengths) && !rows.overlaps(offsets)) return {};
        constexpr int64_t alignment = OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT;
        const int64_t step = alignment / out.element_size();
        const int64_t width = (int64_t(args.topk) + step - 1) / step * step;
        auto buffer = at::empty({args.batch_size, width}, out.options()).narrow(1, 0, args.topk);
        // A NaN sentinel can leave the other output slots untouched.
        if (!args.abort_when_nan_found) buffer.copy_(out);
        ptr = buffer.data_ptr();
        stride = buffer.stride(0);
        return buffer;
    };

    // All input and metadata reads must complete before an overlapping output
    // is written, including reads in another CTA, retry, or output kernel.
    at::NoGradGuard no_grad;
    auto index_buffer = stage_output(output_index, indices, args.output_index, args.stride_output_index_batch);
    auto value_buffer = output_value ?
        stage_output(*output_value, values, args.output_value, args.stride_output_value_batch) : torch::Tensor{};
    if (output_index.scalar_type() == at::kInt)
        topk_select_fp32::run_topk_select_kernel<int32_t>(args, input, policy);
    else
        topk_select_fp32::run_topk_select_kernel<int64_t>(args, input, policy);
    if (index_buffer.defined()) output_index.copy_(index_buffer);
    if (value_buffer.defined()) output_value->copy_(value_buffer);
}

static void check_topk_mode(int mode) {
    TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 (fast) or 1 (increase)");
}

void topk(
    torch::Tensor &input,
    int topk,
    c10::optional<torch::Tensor> &begin,
    c10::optional<torch::Tensor> &end,
    bool sorted_value,
    bool sorted_index,
    c10::optional<torch::Tensor> &output_value,
    torch::Tensor &output_index,
    c10::optional<torch::Tensor> &output_idx_offset,
    int idx_oob_fill_value,
    float value_oob_fill_value,
    bool return_value,
    bool abort_when_nan_found,
    int mode = 0
) {
    const bool is_fp32 = input.scalar_type() == at::kFloat;
    check_topk_mode(mode);
    TORCH_CHECK(is_fp32 || mode == 0,
                "Only float32 inputs support mode='increase'");
    TORCH_CHECK(input.dim() == 2, "input must have two dimensions");
    int64_t batch_size = input.size(0);
    int64_t vocab_size = input.size(1);
    at::ScalarType value_t = input.scalar_type();
    at::ScalarType output_index_t = output_index.scalar_type();

    TORCH_CHECK(is_fp32 || value_t == at::kBFloat16, "PPU DeepSelect supports bfloat16 and float32 input only");
    TORCH_CHECK(vocab_size < MAX_VOCAB_SIZE, "vocab_size must be < 2^23");
    TORCH_CHECK(is_fp32 || !sorted_value, "sorting by value is not supported for bfloat16");
    TORCH_CHECK(topk > 0, "topk must > 0");
    TORCH_CHECK(topk <= 4096, "topk must be <= 4096");
    TORCH_CHECK((uint64_t)batch_size <= std::numeric_limits<uint32_t>::max(),
                "batch size exceeds uint32 capacity");
    TORCH_CHECK(!(sorted_value && !return_value), "`return_value` must be enabled when `sorted_value` is True");
    TORCH_CHECK(!(sorted_value && sorted_index), "`sorted_value` and `sorted_index` cannot be used at the same time");
    TORCH_CHECK(!begin.has_value(), "`begin` is not supported currently");
    if (return_value) {
        TORCH_CHECK(output_value.has_value(), "`output_value` must not be `None` when `return_value` is True");
    } else {
        TORCH_CHECK(!output_value.has_value(), "`output_value` must be `None` when `return_value` is False");
    }

    KU_CHECK_DEVICE(input);
    const auto check_device = [&](const auto &tensor) {
        TORCH_CHECK(ku::_check_optional_tensor(tensor, [&](const at::Tensor &t) {
            return t.device() == input.device();
        }), "all tensors must be on the input device");
    };
    check_device(end);
    check_device(output_value);
    check_device(output_index);
    check_device(output_idx_offset);

    KU_CHECK_SHAPE(input, batch_size, vocab_size);
    KU_CHECK_SHAPE(end, batch_size);
    KU_CHECK_SHAPE(output_value, batch_size, topk);
    KU_CHECK_SHAPE(output_index, batch_size, topk);
    KU_CHECK_SHAPE(output_idx_offset, batch_size);

    KU_CHECK_DTYPE(end, at::kInt);
    KU_CHECK_DTYPE(output_value, value_t);
    KU_CHECK_DTYPE(output_idx_offset, at::kInt);

    KU_CHECK_LAST_DIM_CONTIGUOUS(input);
    KU_CHECK_CONTIGUOUS(end);
    KU_CHECK_LAST_DIM_CONTIGUOUS(output_value);
    KU_CHECK_LAST_DIM_CONTIGUOUS(output_index);
    KU_CHECK_CONTIGUOUS(output_idx_offset);

    TORCH_CHECK(batch_size <= 1 || output_index.stride(0) >= topk, "output_index rows overlap");
    if (output_value) {
        TORCH_CHECK(batch_size <= 1 || output_value->stride(0) >= topk, "output_value rows overlap");
    }

    auto check_alignment = [is_fp32](const char *tensor_name, const torch::Tensor &tensor, uint32_t stride_alignment_bytes) {
        constexpr uint32_t base_alignment_bytes = 16;
        if (!is_fp32) {
            TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % base_alignment_bytes == 0,
                        tensor_name, " base address must be ", base_alignment_bytes, "-byte aligned");
        }
        int64_t cur_stride = tensor.stride(0);
        uint64_t itemsize = tensor.dtype().itemsize();
        TORCH_CHECK(cur_stride * itemsize % stride_alignment_bytes == 0,
            std::format("{}.stride(0) (currently {} numbers) must be a multiple of {} Bytes ({} numbers)",
                tensor_name, cur_stride,
                stride_alignment_bytes, stride_alignment_bytes / itemsize
            )
        );
    };
    check_alignment("output_index", output_index, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    if (output_value.has_value()) {
        check_alignment("output_value", *output_value, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT);
    }

    TopkSelectArgs args = {
        (uint32_t)batch_size,
        (uint32_t)vocab_size,
        (uint32_t)topk,
        0,

        input.data_ptr(),
        ku::get_optional_tensor_ptr<void>(output_value),
        output_index.data_ptr(),
        ku::get_optional_tensor_ptr<int>(end),
        ku::get_optional_tensor_ptr<int>(output_idx_offset),

        (uint64_t)input.stride(0),
        output_value.has_value() ? (uint64_t)output_value->stride(0) : 0,
        (uint64_t)output_index.stride(0),

        sorted_value, sorted_index, return_value,
        idx_oob_fill_value, value_oob_fill_value, abort_when_nan_found,
        static_cast<uint8_t>(mode),
        0
    };
    const bool supports_unaligned_rows = is_fp32 && output_index_t == at::kInt &&
        vocab_size < MAX_VOCAB_SIZE && input.stride(0) >= vocab_size &&
        topk_select_fp32::use_fixed_radix<int32_t>(args);
    if (!supports_unaligned_rows) check_alignment("input", input, INPUT_STRIDE_ALIGNMENT_REQUIREMENT);

    c10::cuda::CUDAGuard input_device_guard(input.device());
    const auto device = input.get_device();
    const auto& device_state = validated_ppu(device);
    device_state.configure(args);
    args.stream = reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream(device).stream());

    TORCH_CHECK(output_index_t == at::kInt || output_index_t == at::kLong,
                "output_idx dtype must be torch.int32 or torch.int64");
    if (batch_size == 0) return;
    if (output_value) {
        TORCH_CHECK(!TensorRows(output_index).overlaps(TensorRows(*output_value)),
                    "output_index and output_value rows overlap");
    }
    if (is_fp32) {
        dispatch_fp32(args, input, end, output_idx_offset, output_value, output_index, device_state.policy);
        return;
    }

    // BF16 writes directly to the caller's buffers. FP32 stages overlapping outputs.
    const TensorRows scores(input), lengths(end), offsets(output_idx_offset);
    const auto check_disjoint = [&](const TensorRows& rows) {
        TORCH_CHECK(!rows.overlaps(scores) && !rows.overlaps(lengths) && !rows.overlaps(offsets),
                    "BF16 outputs must not overlap input, end or output_idx_offset");
    };
    check_disjoint(TensorRows(output_index));
    if (output_value) check_disjoint(TensorRows(*output_value));

    torch::Tensor cooperative_workspace;
    if (device_state.properties.cooperativeLaunch && wants_workspace(args, false, output_index_t))
        cooperative_workspace = allocate_cooperative_workspace(input, args);

    const bool single_wave = topk_arch::Bf16ArchPolicy::single_wave(args.batch_size, args.num_sms);
    if (output_index_t == at::kInt) {
        dispatch_topk<int32_t>(args, single_wave);
    } else {
        dispatch_topk<int64_t>(args, single_wave);
    }
}

static bool paged_output_overlaps(const torch::Tensor &out, const torch::Tensor &input) {
    if (out.numel() == 0 || input.numel() == 0) return false;

    const auto out_row_bytes = out.size(1) * out.element_size();
    const auto input_row_bytes = input.size(-1) * input.element_size();
    const auto out_stride = out.stride(0) * out.element_size();
    const auto input_stride = input.dim() == 2 ? input.stride(0) * input.element_size() : 0;
    const auto out_rows = out.size(0);
    const auto input_rows = input_stride ? input.size(0) : 1;
    auto out_row = reinterpret_cast<uintptr_t>(out.data_ptr());
    auto input_row = reinterpret_cast<uintptr_t>(input.data_ptr());
    if (out_row + (out_rows - 1) * out_stride + out_row_bytes <= input_row ||
        input_row + (input_rows - 1) * input_stride + input_row_bytes <= out_row) {
        return false;
    }

    // Views can share an allocation while using disjoint intervals in every row.
    for (int64_t i = 0, j = 0; i < out_rows && j < input_rows;) {
        if (out_row + out_row_bytes <= input_row) {
            ++i;
            out_row += out_stride;
        } else if (input_row + input_row_bytes <= out_row) {
            ++j;
            input_row += input_stride;
        } else {
            return true;
        }
    }
    return false;
}

static void topk_decode(
    torch::Tensor &input,
    torch::Tensor &seq_lens,
    int topk,
    int next_n,
    torch::Tensor &output_index,
    int idx_oob_fill_value,
    bool abort_when_nan_found,
    int mode = 1
) {
    check_topk_mode(mode);
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "topk_decode only supports torch.float32 logits in this version");
    TORCH_CHECK(input.dim() == 2, "logits must have two dimensions");
    const int64_t batch_size = input.size(0);
    const int64_t vocab_size = input.size(1);
    TORCH_CHECK(vocab_size < MAX_VOCAB_SIZE, "vocab_size must be < 2^23");
    TORCH_CHECK(topk == 512 || topk == 1024 || topk == 2048,
                "topk_decode topk must be 512, 1024, or 2048");
    TORCH_CHECK(next_n >= 1 && next_n <= std::numeric_limits<uint16_t>::max(),
                "next_n must be in [1, 65535]");
    TORCH_CHECK((uint64_t)batch_size <= std::numeric_limits<uint32_t>::max(),
                "batch size exceeds uint32 capacity");
    TORCH_CHECK(batch_size % next_n == 0,
                "logits.shape[0] must be divisible by next_n");
    const int64_t num_requests = batch_size / next_n;

    KU_CHECK_DEVICE(input);
    TORCH_CHECK(seq_lens.device() == input.device() && seq_lens.scalar_type() == at::kInt &&
                seq_lens.dim() == 1 && seq_lens.is_contiguous() && seq_lens.numel() == num_requests,
                "seq_lens must be a contiguous 1D int32 tensor on logits device with numel * next_n == logits.shape[0]");
    TORCH_CHECK(output_index.device() == input.device() && output_index.scalar_type() == at::kInt &&
                output_index.dim() == 2 && output_index.size(0) == batch_size && output_index.size(1) == topk,
                "output_index must be an int32 [BS, K] tensor on logits device");
    KU_CHECK_LAST_DIM_CONTIGUOUS(input);
    KU_CHECK_LAST_DIM_CONTIGUOUS(output_index);
    TORCH_CHECK(batch_size <= 1 || output_index.stride(0) >= topk, "output_index rows overlap");
    TORCH_CHECK(input.stride(0) >= vocab_size, "logits.stride(0) must be >= logits.shape[1]");
    constexpr uint64_t input_elem_align = INPUT_STRIDE_ALIGNMENT_REQUIREMENT / sizeof(float);
    TORCH_CHECK((uint64_t)input.stride(0) % input_elem_align == 0,
                "logits.stride(0) must be a multiple of 256 elements (1024 bytes)");
    constexpr uint64_t output_elem_align = OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT / sizeof(int32_t);
    TORCH_CHECK((uint64_t)output_index.stride(0) % output_elem_align == 0,
                "output_index.stride(0) must be a multiple of 8 elements (32 bytes)");

    if (batch_size == 0) return;

    const uint8_t flags = static_cast<uint8_t>(mode) | DET_DECODE_FLAGS;
    TopkSelectArgs args = {
        (uint32_t)batch_size,
        (uint32_t)vocab_size,
        (uint32_t)topk,
        0,

        input.data_ptr(),
        nullptr,
        output_index.data_ptr(),
        seq_lens.data_ptr<int32_t>(),
        nullptr,

        (uint64_t)input.stride(0),
        0,
        (uint64_t)output_index.stride(0),

        false, false, false,
        idx_oob_fill_value, -std::numeric_limits<float>::infinity(), abort_when_nan_found,
        flags,
        static_cast<uint16_t>(next_n)
    };

    c10::cuda::CUDAGuard input_device_guard(input.device());
    const auto device = input.get_device();
    const auto& device_state = validated_ppu(device);
    device_state.configure(args);
    args.stream = reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream(device).stream());

    c10::optional<torch::Tensor> end_opt = seq_lens;
    c10::optional<torch::Tensor> none_opt = c10::nullopt;
    dispatch_fp32(args, input, end_opt, none_opt, none_opt, output_index, device_state.policy);
}

static void topk_page_transform(torch::Tensor input, int64_t k, torch::Tensor pages, int64_t page_size,
                                c10::optional<torch::Tensor> end, bool sorted_index, torch::Tensor out,
                                int32_t fill, bool abort_nan, int mode = 0) {
    TORCH_CHECK(mode == 0,
                "topk_page_transform only supports mode='fast' (0) in this version");
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16 && input.dim() == 2 && input.stride(1) == 1,
                "expected BF16 scores with contiguous columns on PPU");
    const auto rows = input.size(0), width = input.size(1);
    TORCH_CHECK(k > 0 && k <= 4096 && width < MAX_VOCAB_SIZE && rows <= INT32_MAX, "invalid TopK shape");
    TORCH_CHECK(page_size > 0 && page_size <= INT32_MAX && !(page_size & (page_size - 1)),
                "page_size must be a positive power of two");
    TORCH_CHECK(pages.device() == input.device() && pages.scalar_type() == at::kInt && pages.dim() == 2 &&
                pages.size(0) == rows && pages.stride(1) == 1 &&
                pages.size(1) >= (width + page_size - 1) / page_size, "invalid page_table shape, dtype, device or stride");
    TORCH_CHECK(out.device() == input.device() && out.scalar_type() == at::kInt && out.dim() == 2 &&
                out.size(0) == rows && out.size(1) == k && out.stride(1) == 1 && (rows <= 1 || out.stride(0) >= k),
                "invalid output_idx shape, dtype, device or stride");
    if (end) TORCH_CHECK(end->device() == input.device() && end->scalar_type() == at::kInt && end->dim() == 1 &&
                         end->numel() == rows && end->is_contiguous(), "invalid end vector");
    if (!rows) return;
    TORCH_CHECK(!paged_output_overlaps(out, input), "output_idx must not overlap input");
    TORCH_CHECK(!paged_output_overlaps(out, pages), "output_idx must not overlap page_table");
    TORCH_CHECK(!end || !paged_output_overlaps(out, *end), "output_idx must not overlap end");
    c10::cuda::CUDAGuard guard(input.device());
    const auto& device_state = validated_ppu(input.get_device());
    TopkSelectArgs args{};
    device_state.configure(args);
    args.batch_size = rows; args.vocab_size = width; args.topk = k;
    args.input = input.data_ptr(); args.output_index = out.data_ptr();
    args.stride_input_batch = input.stride(0); args.stride_output_index_batch = out.stride(0);
    args.end_ptr = end ? end->data_ptr<int32_t>() : nullptr;
    args.idx_oob_fill_value = fill; args.sorted_index = sorted_index; args.abort_when_nan_found = abort_nan;
    args.stream = reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream(input.get_device()).stream());
    torch::Tensor cooperative_workspace;
    if (device_state.properties.cooperativeLaunch && wants_workspace(args, true, at::kInt))
        cooperative_workspace = allocate_cooperative_workspace(input, args);
    topk_select_bf16_normal::run_paged_topk(args, pages.data_ptr<int32_t>(), pages.stride(0), __builtin_ctz(page_size));
}

torch::Tensor topk_fp16(
    torch::Tensor &score,
    int64_t topk,
    c10::optional<torch::Tensor> &valid,
    c10::optional<torch::Tensor> &output,
    c10::optional<torch::Tensor> &output_length,
    int64_t force_begin,
    int64_t force_end,
    int64_t valid_capacity
) {
    TORCH_CHECK(score.is_cuda(), "score must be on a CUDA/PPU device");
    TORCH_CHECK(score.scalar_type() == at::kHalf, "score must be torch.float16");
    TORCH_CHECK(score.dim() == 2 && score.is_contiguous(), "score must be contiguous 2D [rows, blocks]");
    const int64_t rows = score.size(0);
    const int64_t blocks = score.size(1);
    TORCH_CHECK(rows >= 0 && rows <= INT32_MAX, "rows must be in [0, INT32_MAX]");
    TORCH_CHECK(blocks > 0 && blocks <= 65536, "blocks must be in [1, 65536]");
    TORCH_CHECK(topk >= 1 && topk <= static_cast<int64_t>(topk_select_fp16::kMaxTopkFp16),
                "topk must be in [1, 128]");
    TORCH_CHECK(force_begin >= 0 && force_end >= 0 &&
                force_begin <= topk && force_end <= topk - force_begin,
                "forced block counts must fit within topk");
    TORCH_CHECK(valid_capacity >= 0 && valid_capacity <= blocks,
                "valid_capacity must be in [0, blocks]");
    if (output) {
        TORCH_CHECK(output->device() == score.device() && output->scalar_type() == at::kInt && output->is_contiguous(),
                    "output must be contiguous int32 on score device");
        const bool out_2d = (output->dim() == 2 && output->size(0) == rows && output->size(1) == topk);
        const bool out_3d = (output->dim() == 3 && output->size(0) == 1 && output->size(1) == rows && output->size(2) == topk);
        TORCH_CHECK(out_2d || out_3d, "output must have shape [rows, topk] or [1, rows, topk]");
    }
    if (valid) {
        TORCH_CHECK(valid->device() == score.device() && valid->scalar_type() == at::kInt &&
                    valid->dim() == 1 && valid->size(0) == rows && valid->is_contiguous(),
                    "valid must be contiguous int32 [rows] on score device");
    }
    if (output_length) {
        TORCH_CHECK(output_length->device() == score.device() && output_length->scalar_type() == at::kInt &&
                    output_length->is_contiguous(),
                    "output_length must be contiguous int32 on score device");
        const bool len_1d = (output_length->dim() == 1 && output_length->size(0) == rows);
        const bool len_2d = (output_length->dim() == 2 && output_length->size(0) == 1 && output_length->size(1) == rows);
        TORCH_CHECK(len_1d || len_2d, "output_length must have shape [rows] or [1, rows]");
    }

    auto contiguous_overlaps = [](const torch::Tensor& a, const torch::Tensor& b) -> bool {
        if (a.numel() == 0 || b.numel() == 0) return false;
        const auto a_begin = reinterpret_cast<uintptr_t>(a.data_ptr());
        const auto a_end = a_begin + static_cast<uintptr_t>(a.numel()) * a.element_size();
        const auto b_begin = reinterpret_cast<uintptr_t>(b.data_ptr());
        const auto b_end = b_begin + static_cast<uintptr_t>(b.numel()) * b.element_size();
        return a_begin < b_end && b_begin < a_end;
    };
    if (rows > 0) {
        if (output) {
            TORCH_CHECK(!contiguous_overlaps(*output, score), "output must not overlap score");
            TORCH_CHECK(!valid || !contiguous_overlaps(*output, *valid), "output must not overlap valid");
        }
        if (output_length) {
            TORCH_CHECK(!contiguous_overlaps(*output_length, score), "output_length must not overlap score");
            TORCH_CHECK(!output || !contiguous_overlaps(*output_length, *output), "output_length must not overlap output");
            TORCH_CHECK(!valid || !contiguous_overlaps(*output_length, *valid), "output_length must not overlap valid");
        }
    }

    c10::cuda::CUDAGuard guard(score.device());
    if (rows == 0) {
        return output ? *output : torch::empty({1, 0, topk}, score.options().dtype(at::kInt));
    }

    validated_ppu(score.get_device());
    torch::Tensor out = output ? *output : torch::empty({1, rows, topk}, score.options().dtype(at::kInt));
    topk_select_fp16::TopkFp16Args args{};
    args.score = score.data_ptr();
    args.output = out.data_ptr<int32_t>();
    args.valid = valid ? valid->data_ptr<int32_t>() : nullptr;
    args.output_length = output_length ? output_length->data_ptr<int32_t>() : nullptr;
    args.rows = static_cast<uint32_t>(rows);
    args.blocks = static_cast<uint32_t>(blocks);
    args.topk = static_cast<uint32_t>(topk);
    args.force_begin = static_cast<uint32_t>(force_begin);
    args.force_end = static_cast<uint32_t>(force_end);
    args.valid_capacity = static_cast<uint32_t>(valid_capacity);
    args.stream = reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream(score.get_device()).stream());
    const auto status = topk_select_fp16::run_topk_fp16(args);
    TORCH_CHECK(status == hggcSuccess, "topk_fp16 launch failed: ", hggcGetErrorString(status));
    return out;
}

std::pair<uint32_t, uint32_t> get_alignment_requirement() {
    return {INPUT_STRIDE_ALIGNMENT_REQUIREMENT, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("topk", &topk,
          py::arg("input"), py::arg("topk"), py::arg("begin"), py::arg("end"),
          py::arg("sorted_value"), py::arg("sorted_index"),
          py::arg("output_value"), py::arg("output_index"),
          py::arg("output_idx_offset"), py::arg("idx_oob_fill_value"),
          py::arg("value_oob_fill_value"), py::arg("return_value"),
          py::arg("abort_when_nan_found"), py::arg("mode") = 0);
    m.def("topk_decode", &topk_decode,
          py::arg("input"), py::arg("seq_lens"), py::arg("topk"), py::arg("next_n"),
          py::arg("output_index"), py::arg("idx_oob_fill_value"),
          py::arg("abort_when_nan_found"), py::arg("mode") = 1);
    m.def("topk_page_transform", &topk_page_transform,
          py::arg("input"), py::arg("topk"), py::arg("page_table"), py::arg("page_size"),
          py::arg("end"), py::arg("sorted_index"), py::arg("output_idx"),
          py::arg("idx_oob_fill_value"), py::arg("abort_when_nan_found"),
          py::arg("mode") = 0);
    m.def("topk_fp16", &topk_fp16);
    m.def("get_alignment_requirement", &get_alignment_requirement);
}
