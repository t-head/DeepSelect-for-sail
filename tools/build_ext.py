import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def ppu_arch_flags(value):
    supported = ("ppu_10", "ppu_15")
    if not value.strip():
        requested = set(supported)
    else:
        requested = {arch.strip() for arch in value.split(";")}
        if not requested.issubset(supported):
            raise ValueError(
                f"Invalid PYTORCH_SAIL_ARCH={value!r}; use ppu_10, ppu_15, "
                "or ppu_10;ppu_15"
            )
    return [f"-arch={arch}" for arch in supported if arch in requested]


def ppu_wheel_version(version, arch_flags):
    if len(arch_flags) != 1:
        return version
    arch = arch_flags[0].removeprefix("-arch=").replace("_", "")
    separator = "." if "+" in version else "+"
    return f"{version}{separator}arch.{arch}"


def device_build_ext(base, compiler, arch_flags, includes, sources):
    class DeviceBuild(base):
        def build_extensions(self):
            jobs = int(os.environ.get("MAX_JOBS", "4"))
            if jobs < 1:
                raise ValueError("MAX_JOBS must be positive")
            build_dir = Path(self.build_temp).resolve()
            flags = [compiler, *arch_flags, "-std=c++20", "-O3", "-Xcompiler", "-fPIC"]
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
