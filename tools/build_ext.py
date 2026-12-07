import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


PPU_ARCH_CODES = {"ppu_10": 100, "ppu_15": 150}


def resolve_ppu_arch(compiler, requested):
    if requested in PPU_ARCH_CODES:
        return requested, PPU_ARCH_CODES[requested]
    if requested != "auto":
        raise ValueError("DEEP_SELECT_PPU_ARCH must be auto, ppu_10, or ppu_15")
    command = [compiler, "-arch=native", "--dryrun", "-x", "hg", os.devnull, "-o", os.devnull]
    hint = "Set DEEP_SELECT_PPU_ARCH=ppu_10 or ppu_15 explicitly."
    try:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"hgcc native architecture detection failed: {error}. {hint}") from error
    if result.returncode:
        raise RuntimeError(f"hgcc native architecture detection failed. {hint}\n{result.stdout}")
    for line in result.stdout.splitlines():
        if not line.lstrip().startswith("#$") and re.search(r"\b(?:error|fatal)\b", line, re.I):
            raise RuntimeError(f"hgcc native architecture detection failed: {line.strip()}. {hint}")
    codes = {int(code) for code in re.findall(r"-D__HGGC_ARCH__=(\d+)\b", result.stdout)}
    for name, code in PPU_ARCH_CODES.items():
        if codes == {code}:
            return name, code
    raise RuntimeError(f"hgcc native architecture detection returned {sorted(codes)}. {hint}")


def device_build_ext(base, compiler, arch, includes, sources):
    class DeviceBuild(base):
        def build_extensions(self):
            jobs = int(os.environ.get("MAX_JOBS", "4"))
            if jobs < 1:
                raise ValueError("MAX_JOBS must be positive")
            build_dir = Path(self.build_temp).resolve()
            flags = [compiler, arch, "-std=c++20", "-O3", "-Xcompiler", "-fPIC"]
            flags.extend("-I" + str(path) for path in includes)

            def compile_source(item):
                source, suffix, extra_flags = item
                output = build_dir / Path(source).with_suffix(suffix)
                output.parent.mkdir(parents=True, exist_ok=True)
                command = [*flags, *extra_flags, "-c", source, "-o", str(output)]
                self.announce(" ".join(command), level=2)
                subprocess.run(command, check=True)
                return str(output)

            with ThreadPoolExecutor(max_workers=jobs) as pool:
                objects = list(pool.map(compile_source, sources))
            for extension in self.extensions:
                extension.extra_objects.extend(objects)
                extension.depends.extend(objects)
            super().build_extensions()

    return DeviceBuild
