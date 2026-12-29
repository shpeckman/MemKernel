"""Puts the compiled `memkernel._native` into the wheel. All other settings are in pyproject.toml."""
import shutil
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CopyNative(build_ext):
    """Copies the module that the CMake build of cpp/ left in memkernel/, or stops when it could not be imported."""

    def run(self) -> None:
        if self.inplace or self.editable_mode:
            return  # used from memkernel/ itself, and may be built later
        super().run()

    def build_extension(self, ext: Extension) -> None:
        built = Path(__file__).resolve().parent / self.get_ext_filename(ext.name)
        if not built.is_file():
            raise SystemExit(
                f"error: {built} not found. pip does not compile the C++ part: build cpp/ with this Python first "
                "(README.md, section 1), or install a wheel from the releases page."
            )
        target = Path(self.get_ext_fullpath(ext.name))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, target)


setup(ext_modules=[Extension("memkernel._native", sources=[])], cmdclass={"build_ext": CopyNative})
