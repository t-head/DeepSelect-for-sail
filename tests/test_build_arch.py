import unittest
from pathlib import Path
from runpy import run_path


TOOLS = run_path(str(Path(__file__).resolve().parents[1] / "tools/build_ext.py"))


class TestBuildArch(unittest.TestCase):
    def test_default_and_dual_arch(self):
        for value in ("", "  ", "ppu_10;ppu_15", "ppu_15 ; ppu_10"):
            with self.subTest(value=value):
                flags = TOOLS["ppu_arch_flags"](value)
                self.assertEqual(flags, ["-arch=ppu_10", "-arch=ppu_15"])
                self.assertEqual(TOOLS["ppu_wheel_version"]("1.0.0", flags), "1.0.0")

    def test_single_arch_and_wheel_version(self):
        for arch, tag in (("ppu_10", "ppu10"), ("ppu_15", "ppu15")):
            with self.subTest(arch=arch):
                flags = TOOLS["ppu_arch_flags"](arch)
                self.assertEqual(flags, [f"-arch={arch}"])
                self.assertEqual(
                    TOOLS["ppu_wheel_version"]("1.0.0", flags), f"1.0.0+arch.{tag}"
                )
                self.assertEqual(
                    TOOLS["ppu_wheel_version"]("1.0.0+dev", flags),
                    f"1.0.0+dev.arch.{tag}",
                )

    def test_reject_unsupported_arch(self):
        for value in ("sm89", "ppu_15;bad", "ppu_10,", "ppu_15;"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "PYTORCH_SAIL_ARCH"):
                    TOOLS["ppu_arch_flags"](value)


if __name__ == "__main__":
    unittest.main()
