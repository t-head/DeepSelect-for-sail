#include <cstdint>
#include <limits>
#include <optional>

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "kerutils/supplemental/torch_tensors.h"
#include "ppu_kernels/v3/topk_select.h"
#include "ppu_kernels/v3_fp32/topk_select.h"
#include "structs.h"

#ifndef DEEP_SELECT_BUILT_PPU_ARCH
#error "The native build must define DEEP_SELECT_BUILT_PPU_ARCH"
#endif

using topk_select_fp32::PpuTarget;

static constexpr auto kBuiltPpuTargetCode = DEEP_SELECT_BUILT_PPU_ARCH;
static_assert(kBuiltPpuTargetCode == static_cast<uint32_t>(PpuTarget::Ppu10) ||
              kBuiltPpuTargetCode == static_cast<uint32_t>(PpuTarget::Ppu15),
              "DeepSelect PPU: unsupported build target");
static constexpr auto kBuiltPpuTarget = static_cast<PpuTarget>(kBuiltPpuTargetCode);

static uint32_t runtime_ppu_target_code(const hggcDeviceProp& properties) {
    if (properties.major == 8 && properties.minor == 0)
        return static_cast<uint32_t>(PpuTarget::Ppu10);
    if (properties.major == 8 && properties.minor == 9)
        return static_cast<uint32_t>(PpuTarget::Ppu15);
    return 0;
}

struct ValidatedPpu {
    int device = -1;
    hggcDeviceProp properties{};
    std::optional<topk_select_fp32::ArchPolicy> fp32_policy;

    const topk_select_fp32::ArchPolicy& policy() {
        using namespace topk_select_fp32;
        if (!fp32_policy) {
            auto value = make_arch_policy(kBuiltPpuTarget,
                                          properties.multiProcessorCount,
                                          properties.sharedMemPerBlockOptin,
                                          properties.maxThreadsPerMultiProcessor);
            apply_test_policy_overrides(value);
            validate_arch_policy(value);
            fp32_policy = value;
        }
        return *fp32_policy;
    }
};

static ValidatedPpu& validated_ppu(int device) {
    static thread_local ValidatedPpu cached;
    if (cached.device == device) return cached;
    hggcDeviceProp properties{};
    const auto status = hggcGetDeviceProperties(&properties, device);
    TORCH_CHECK(status == hggcSuccess, hggcGetErrorString(status));
    const uint32_t target_code = runtime_ppu_target_code(properties);
    TORCH_CHECK(target_code != 0, "DeepSelect PPU: unknown architecture for device ", device,
                " (compatibility capability ", properties.major, ".", properties.minor,
                "), extension built for architecture code ", kBuiltPpuTargetCode);
    TORCH_CHECK(target_code == kBuiltPpuTargetCode,
                "DeepSelect PPU: extension built for architecture code ", kBuiltPpuTargetCode,
                " but device ", device, " (compatibility capability ", properties.major, ".",
                properties.minor, ") has architecture code ", target_code);
    cached = {device, properties, std::nullopt};
    return cached;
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

static torch::Tensor allocate_cooperative_workspace(const torch::Tensor &input, TopkSelectArgs &args) {
    int supported = 0;
    const auto status = hggcDeviceGetAttribute(&supported, hggcDevAttrCooperativeLaunch, input.get_device());
    TORCH_CHECK(status == hggcSuccess, hggcGetErrorString(status));
    if (!supported) return {};
    auto workspace = torch::empty({args.batch_size, PPU_TOPK_SPLIT_COUNT, PPU_TOPK_SPLIT_WORKSPACE_SLOTS},
                                  input.options().dtype(at::kInt));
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
    TORCH_CHECK(!indices.overlaps(values), "output_index and output_value rows overlap");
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
    bool abort_when_nan_found
) {
    const bool is_fp32 = input.scalar_type() == at::kFloat;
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

        input.data_ptr(),
        ku::get_optional_tensor_ptr<void>(output_value),
        output_index.data_ptr(),
        ku::get_optional_tensor_ptr<int>(end),
        ku::get_optional_tensor_ptr<int>(output_idx_offset),

        (uint64_t)input.stride(0),
        output_value.has_value() ? (uint64_t)output_value->stride(0) : 0,
        (uint64_t)output_index.stride(0),

        sorted_value, sorted_index, return_value,
        idx_oob_fill_value, value_oob_fill_value, abort_when_nan_found
    };
    const bool supports_unaligned_rows = is_fp32 && output_index_t == at::kInt &&
        vocab_size < MAX_VOCAB_SIZE && input.stride(0) >= vocab_size &&
        topk_select_fp32::use_fixed_radix<int32_t>(args);
    if (!supports_unaligned_rows) check_alignment("input", input, INPUT_STRIDE_ALIGNMENT_REQUIREMENT);

    c10::cuda::CUDAGuard input_device_guard(input.device());
    const auto device = input.get_device();
    auto& device_state = validated_ppu(device);
    const auto& properties = device_state.properties;
    args.shared_memory_size_per_sm = properties.sharedMemPerBlockOptin;
    args.stream = reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream(device).stream());

    TORCH_CHECK(output_index_t == at::kInt || output_index_t == at::kLong,
                "output_idx dtype must be torch.int32 or torch.int64");
    if (batch_size == 0) return;
    if (is_fp32) {
        dispatch_fp32(args, input, end, output_idx_offset, output_value, output_index, device_state.policy());
        return;
    }

    torch::Tensor cooperative_workspace;
    if (batch_size <= PPU_TOPK_MAX_SPLIT_BATCH && vocab_size > 131072 && topk <= 1024)
        cooperative_workspace = allocate_cooperative_workspace(input, args);

    const bool single_wave = batch_size <= properties.multiProcessorCount;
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

static void topk_page_transform(torch::Tensor input, int64_t k, torch::Tensor pages, int64_t page_size,
                                c10::optional<torch::Tensor> end, bool sorted_index, torch::Tensor out,
                                int32_t fill, bool abort_nan) {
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
    validated_ppu(input.get_device());
    TopkSelectArgs args{};
    args.batch_size = rows; args.vocab_size = width; args.topk = k;
    args.input = input.data_ptr(); args.output_index = out.data_ptr();
    args.stride_input_batch = input.stride(0); args.stride_output_index_batch = out.stride(0);
    args.end_ptr = end ? end->data_ptr<int32_t>() : nullptr;
    args.idx_oob_fill_value = fill; args.sorted_index = sorted_index; args.abort_when_nan_found = abort_nan;
    args.stream = reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream(input.get_device()).stream());
    torch::Tensor cooperative_workspace;
    if (rows <= PPU_TOPK_MAX_SPLIT_BATCH && width >= 524288 && topk_select_bf16_normal::can_use_paged_k512(args))
        cooperative_workspace = allocate_cooperative_workspace(input, args);
    topk_select_bf16_normal::run_paged_topk(args, pages.data_ptr<int32_t>(), pages.stride(0), __builtin_ctz(page_size));
}

std::pair<uint32_t, uint32_t> get_alignment_requirement() {
    return {INPUT_STRIDE_ALIGNMENT_REQUIREMENT, OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("topk", &topk);
    m.def("topk_page_transform", &topk_page_transform);
    m.def("get_alignment_requirement", &get_alignment_requirement);
}
