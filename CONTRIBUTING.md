# Contributing to DeepSelect-for-sail

## Report an issue

Search existing issues before opening a new one. For build or runtime problems, include the command or minimal script that reproduces the issue, the expected and actual results, and any relevant error messages. Include the DeepSelect version or commit, the PPU model, and the PPU SDK, PyTorch, and Python versions.

For TopK issues, include the input shape, data type, row stride, `k`, valid length of each row, and the API you called. For paged TopK, also include the page size, page table layout, and whether you supplied an output buffer. Use a minimal input that you can share publicly.

## Build a development version

Run the commands below from the repository root in an environment with the 890P SDK and PPU PyTorch installed. For build requirements and installation details, see the [README](README.md#build-and-install).

```bash
git submodule update --init --recursive
export PPU_SDK=/usr/local/PPU_SDK
source "$PPU_SDK/envsetup.sh"

wheel_dir=$(mktemp -d)
MAX_JOBS=4 python3 -m pip wheel --no-deps --no-build-isolation . -w "$wheel_dir"
python3 -m pip install --force-reinstall --no-deps "$wheel_dir"/deep_select-*.whl
```

Sync the ACTLIZE submodule after switching commits. If you change the template instantiation configuration, run `python3 scripts/generate_instantiations.py` and review the generated diff.

## Run tests

Choose tests based on the scope of your change and run them on the 890P with the wheel you just built.

| Area changed | Test command |
| --- | --- |
| Standard BF16 TopK | `python3 tests/test_ppu.py --quick` |
| Standard FP32 TopK | `python3 tests/test_ppu.py --quick --dtype fp32` |
| BF16 paged TopK | `python3 tests/test_paged.py` |
| Current stream or graph replay | `python3 tests/test_ppu.py --stream-only`. Add `--dtype fp32` for the FP32 path. |

When fixing a correctness issue, add a regression case to the relevant test. For performance changes, compare results before and after the change using the same hardware, software environment, and inputs. Record the data type, input shape, `k`, valid lengths, and timing method. See the [README development section](README.md#development) for benchmark commands.

## Open a pull request

1. Create a separate branch from the target branch and keep each pull request focused on one change.
2. Follow Conventional Commits. For example, use `fix(ppu): reject overlapping paged outputs`.
3. Link at least one open issue. Describe the reason for the change, its scope, the commands and results used to verify it, and any impact on existing APIs, dependencies, or performance.
4. Merge after the required checks and code review pass. If you add or adapt third-party code, document its source, version, and license, and update the applicable attribution.
