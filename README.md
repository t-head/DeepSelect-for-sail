# DeepSelect for SAIL

DeepSelect provides BF16 and FP32 TopK on Zhenwu 810E and Zhenwu M890. The `deep_select.topk()` API supports per-row valid lengths, `int32` or `int64` indices, and an indices-only mode. The PPU kernels use HGGC and TIX.

## Get the source

```bash
git clone https://github.com/t-head/DeepSelect-for-sail
cd DeepSelect-for-sail
```

Build directly from the repository root without external submodules.

## Build and install

With the PPU SDK and PPU PyTorch installed, the build produces one wheel for both Zhenwu 810E and Zhenwu M890. It also works on a build host without a PPU. The example below uses Python 3.12 and PyTorch 2.13.

```bash
export PPU_SDK=/usr/local/PPU_SDK
source "$PPU_SDK/envsetup.sh"
MAX_JOBS=4 python3 -m pip wheel --no-deps --no-build-isolation . -w dist
python3 -m pip install --force-reinstall --no-deps dist/deep_select-1.0.0-*.whl
```

The SDK's `hgcc` compiler builds the BF16 and FP32 device code. BF16 builds enable `--no-simt` by default. Set `DEEP_SELECT_PPU_NO_SIMT=0` to disable it. FP32 builds compile `indexer/indexer.cu` twice with separate register and histogram options, and compile `sampler/sampler.cu` and `topk_select_public.cu` once each. After reinstalling a wheel with the same version, restart any worker that has loaded the extension.

## Usage

```python
import torch
import deep_select

scores = torch.randn((256, 16384), device=torch.accelerator.current_accelerator(),
                     dtype=torch.bfloat16)
_, indices = deep_select.topk(scores, 512, indices_type=torch.int32, return_value=False)
```

Pass a two-dimensional BF16 or FP32 score tensor with a contiguous last dimension and a row stride aligned to `deep_select.get_stride_requirement()[0]` bytes. Certain FP32 calls with `k=512` also support unaligned row strides. The call returns TopK positions for each row. Valid values of `k` range from 1 to 4096. Use the optional `end` argument to specify the valid length of each row. See the [Python API](deep_select/interface.py) for all parameters.

FP32 `topk` clamps each signed `end` to `[0, input.size(1)]`.
The default `mode="fast"` allows arbitrary ties.
Only FP32 supports `mode="increase"`. It prefers
the smallest logical indices at the cutoff, treats signed zeros as equal,
and returns results in increasing index order. With `sorted=True` it sorts
by descending score and then ascending index. BF16 TopK and paged TopK
support only `fast`. Preallocated `output_val` and `output_idx` must be
disjoint. BF16 outputs must also be disjoint from all inputs.

For FP32 MTP decode, call `topk_decode(logits, seq_lens, topk, next_n)`.
It defaults to `increase` and returns int32 indices. Pass Python integers
or single-element CPU integer tensors for the two static parameters.
Use a contiguous int32 device vector for `seq_lens`, with one entry per
group of `next_n` rows. Its contents can change between graph replays.

For BF16 paged decode, `topk_page_transform()` maps the selected positions directly to physical KV slots.

```python
page_size = 128
num_pages = (scores.size(1) + page_size - 1) // page_size
pages = torch.arange(num_pages, dtype=torch.int32, device=scores.device)
pages = pages.expand(scores.size(0), -1)
slots = deep_select.topk_page_transform(scores, 512, page_table=pages, page_size=page_size)
```

`pages` is an `int32` matrix of shape `[num_rows, num_pages]` on the same device as `scores`. Its last dimension must be contiguous and the page table must cover the full width of `scores`. `page_size` must be a power of two.
The optional `end` argument is a contiguous `int32` vector of per-row valid lengths. The kernel clamps each length to the range from zero to the score matrix width. `output_idx` is an optional `int32` output tensor.
With `sorted_index=True`, the function sorts logical indices before mapping them to physical slots, which may appear in a different order. Short rows are padded with `-1` by default.

## Development

See the [contribution guide](CONTRIBUTING.md) for reporting issues, building development versions, and opening pull requests.

BF16 TopK dispatch is implemented in [topk_select.cuh](csrc/ppu_kernels/v3/topk_select.cuh). [topk_short.cuh](csrc/ppu_kernels/v3/topk_short.cuh) handles short rows. [topk_sampled_long.cuh](csrc/ppu_kernels/v3/topk_sampled_long.cuh) implements sample-based selection and multi-CTA execution for long rows. The PyTorch bindings are in `csrc/api.cpp`, and the dispatch configurations are defined in `csrc/ppu_kernels/v3/topk_select.h`.

FP32 dispatch is implemented in [topk_select.h](csrc/ppu_kernels/v3_fp32/topk_select.h). It selects among [indexer kernels](csrc/ppu_kernels/v3_fp32/indexer/indexer.cu) for eligible unsorted index-only calls, [sampler kernels](csrc/ppu_kernels/v3_fp32/sampler/sampler.cu) for eligible full-width rows, and [general row kernels](csrc/ppu_kernels/v3_fp32/topk_select_public.cuh). The shared [architecture policy](csrc/ppu_kernels/arch_policy.h) configures BF16 and FP32 routes on Zhenwu M890 and Zhenwu 810E.

Explicit BF16 template instantiations are in `csrc/ppu_kernels/v3/instantiations/`, and the FP32 public wrapper is in `csrc/ppu_kernels/v3_fp32/topk_select_public.cu`. Run `python3 scripts/generate_instantiations.py` from the repository root to regenerate them. BF16 file names follow the upstream convention for index type, ordering, returned values, and kernel configuration.

After installing the wheel, run the tests and benchmarks below.

```bash
python tests/test_paged.py                # BF16 fused page-table mapping
python tests/test_ppu.py                  # BF16 correctness cases
python tests/test_ppu.py --dtype fp32     # FP32 correctness and value ordering
python tests/test.py --perf-only --shape 256 16384 512
python tests/test.py --dtype fp32 --perf-only    # Upstream sampler workload with N=129280, K=512, sorted values, and int64 indices
```

The benchmarks use a profiler to measure device kernel time. An FP32 call can launch multiple kernels. Timing spans the start of the first kernel to the end of the last kernel in each call.

## License

DeepSelect retains the upstream [MIT license](LICENSE). The FP32 histogram path adapted from SGLang is covered by [Apache-2.0](third_party/sglang/LICENSE-SGLang).

## Acknowledgments

This project is based on [DeepSeek DeepSelect](https://github.com/deepseek-ai/DeepSelect).
The FP32 histogram TopK is adapted from [SGLang](https://github.com/sgl-project/sglang/blob/b2fc1268302b0083b59e377d1491864567e897c6/python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh).
