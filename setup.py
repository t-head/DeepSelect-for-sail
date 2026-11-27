import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from runpy import run_path

from setuptools import setup


ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
ACTLIZE = CSRC / "3rdparty/actlize"


SUPPORTED_ARCHES = ("ppu_10", "ppu_15")
_ARCH_MARKER = re.compile(r"__HGGC_ARCH__=([0-9]+)(?![0-9A-Za-z_])")
_OVERRIDE_HINT = "Set DEEP_SELECT_PPU_ARCH=ppu_10 or ppu_15 explicitly."


def _detection_error(message):
    return RuntimeError(f"PPU architecture auto-detection failed: {message}. {_OVERRIDE_HINT}")


def _parse_native_arch(output):
    """Resolve the one ISA hgcc reports, using only the __HGGC_ARCH__ number."""
    numbers = {int(value) for value in _ARCH_MARKER.findall(output)}
    if not numbers:
        if "__HGGC_ARCH__" in output:
            raise _detection_error("hgcc native dryrun emitted an unparsable __HGGC_ARCH__ marker")
        raise _detection_error("hgcc native dryrun emitted no __HGGC_ARCH__ marker")
    if len(numbers) != 1:
        raise _detection_error(f"hgcc native dryrun emitted multiple architecture numbers: {sorted(numbers)}")
    # __HGGC_ARCH__ is major*100 + minor*10; hgcc -arch names the same ISA ppu_<major><minor>.
    arch = f"ppu_{numbers.pop() // 10}"
    if arch not in SUPPORTED_ARCHES:
        raise _detection_error(f"hgcc native dryrun resolved unsupported architecture {arch}")
    return arch


def _native_arch(compiler):
    command = [str(compiler), "-arch=native", "--dryrun", "-x", "hg", "/dev/null", "-o", "/dev/null"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        raise _detection_error(f"hgcc native dryrun could not run: {error}") from error
    output = result.stdout + "\n" + result.stderr
    if result.returncode != 0:
        raise _detection_error(f"hgcc native dryrun exited with {result.returncode}: {output.strip()}")
    for line in output.splitlines():
        if not line.lstrip().startswith("#$") and re.search(r"\b(?:error|fatal)\b", line, re.IGNORECASE):
            raise _detection_error(f"hgcc native dryrun reported an error: {line.strip()}")
    return _parse_native_arch(output)


def resolve_build_arch(compiler):
    requested = os.environ.get("DEEP_SELECT_PPU_ARCH", "auto")
    if requested in SUPPORTED_ARCHES:
        return requested
    if requested != "auto":
        raise ValueError("DEEP_SELECT_PPU_ARCH must be auto, ppu_10 or ppu_15")
    return _native_arch(compiler)


def build_options():
    from torch.utils.cpp_extension import BuildExtension, CppExtension, include_paths

    sdk = Path(os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or "/usr/local/PPU_SDK")
    search_path = os.pathsep.join([str(sdk / "bin"), os.environ.get("PATH", "")])
    compiler = shutil.which("hgcc", path=search_path)
    if not compiler:
        raise RuntimeError("hgcc not found. Set PPU_SDK or add the SDK bin directory to PATH")
    sdk = Path(compiler).parent.parent
    arch = resolve_build_arch(compiler)

    generators = run_path(str(ROOT / "scripts/generate_instantiations.py"))
    bf16 = generators["source_files"]()
    fp32 = []
    for source in generators["fp32_source_files"]():
        if source == "csrc/ppu_kernels/v3_fp32/general_topk.cu":
            fp32.extend([
                (source, ".register.o", ["-DPPU_TOPK_REGISTER"]),
                (source, ".histogram.o", ["-DPPU_TOPK_HISTOGRAM", "--no-simt", "-lineinfo"]),
            ])
        else:
            fp32.append((source, ".o", []))
    includes = [CSRC, ACTLIZE / "include", CSRC / "3rdparty/kerutils/include", sdk / "include"]
    host_includes = [*includes, *include_paths(device_type="cuda")]
    host_flags = ["-O3", "-std=c++20", "-Wno-deprecated-declarations"]
    device_flags = [
        "-U__HGGC_NO_HALF_OPERATORS__", "-U__HGGC_NO_HALF_CONVERSIONS__",
        "-U__HGGC_NO_HALF2_OPERATORS__", "-U__HGGC_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math", "--ftz=false", "-lineinfo",
    ]
    if os.environ.get("DEEP_SELECT_PPU_NO_SIMT", "1") == "1":
        device_flags.append("--no-simt")
    library_dirs = [sdk / "lib", sdk / "lib64"]
    runtime = "hggcrt1" if any((d / "libhggcrt1.so").is_file() for d in library_dirs) else "hggcrt"
    ext = CppExtension(
        name="deep_select.deep_select_ppu",
        sources=["csrc/api.cpp"],
        include_dirs=[str(p) for p in host_includes],
        library_dirs=[str(p) for p in library_dirs],
        libraries=["hggc", runtime, "c10_cuda"],
        extra_compile_args={"cxx": host_flags + ["-DNDEBUG"]},
    )
    objects = [(src, ".o", device_flags) for src in bf16] + fp32
    build_ext = run_path(str(ROOT / "tools/build_ext.py"))["device_build_ext"](
        BuildExtension, compiler, f"-arch={arch}", includes, objects)
    options = {"build": {"build_base": "build/ppu_10"}} if arch == "ppu_10" else {}
    return {"ext_modules": [ext], "cmdclass": {"build_ext": build_ext}, "options": options}


if not (ACTLIZE / "include/cutlass/cutlass.h").is_file():
    raise RuntimeError(
        "Build from a Git checkout with ACTLIZE initialized via "
        "'git submodule update --init --recursive'."
    )

setup(
    name="deep_select",
    version=run_path(str(ROOT / "deep_select/__version__.py"))["__version__"],
    description="DeepSelect BF16 and FP32 TopK for ZW810E (PPU 1.0) and 890P (PPU 1.5)",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license_files=[
        "LICENSE",
        "csrc/3rdparty/actlize/LICENSE.txt",
        "third_party/sglang/LICENSE-SGLang",
    ],
    install_requires=["torch>=2.9"],
    packages=["deep_select"],
    zip_safe=False,
    **({} if "sdist" in sys.argv[1:] else build_options()),
)
