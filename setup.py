import os
import shutil
import sys
from pathlib import Path
from runpy import run_path

from setuptools import setup


ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
ACTLIZE = CSRC / "3rdparty/actlize"


def build_options():
    from torch.utils.cpp_extension import BuildExtension, CppExtension, include_paths

    sdk = Path(os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or "/usr/local/PPU_SDK")
    search_path = os.pathsep.join([str(sdk / "bin"), os.environ.get("PATH", "")])
    compiler = shutil.which("hgcc", path=search_path)
    if not compiler:
        raise RuntimeError("hgcc not found. Set PPU_SDK or add the SDK bin directory to PATH")
    sdk = Path(compiler).parent.parent
    builder = run_path(str(ROOT / "tools/build_ext.py"))
    arch, arch_code = builder["resolve_ppu_arch"](compiler, os.environ.get("DEEP_SELECT_PPU_ARCH", "auto"))

    generators = run_path(str(ROOT / "scripts/generate_instantiations.py"))
    bf16 = generators["source_files"]()
    fp32 = []
    for source in generators["fp32_source_files"]():
        if source == "csrc/ppu_kernels/v3_fp32/indexer/indexer.cu":
            register_flags = ["-DPPU_TOPK_REGISTER"]
            # Keep the default register object free of profiling metadata.
            if os.environ.get("DEEP_SELECT_PPU_PROFILE_LINEINFO") == "1":
                register_flags.append("-lineinfo")
            fp32.extend([
                (source, ".register.o", register_flags),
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
        define_macros=[("DEEP_SELECT_BUILT_PPU_ARCH", str(arch_code))],
        extra_compile_args={"cxx": host_flags + ["-DNDEBUG"]},
    )
    objects = [(src, ".o", device_flags) for src in bf16] + fp32
    build_ext = builder["device_build_ext"](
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
    description="DeepSelect BF16 and FP32 TopK for Zhenwu 810E and Zhenwu M890",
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
