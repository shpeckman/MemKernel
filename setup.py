"""Puts the compiled `memkernel._native` into the wheel. All other settings are in pyproject.toml."""
import shutil
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

WINDOWS_LIBRARIES = ("llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll")  # needed by every build of _native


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
                "(README.md, sections 1A to 1D), or install a wheel from the releases page."
            )
        libraries = []
        if built.suffix == ".pyd":  # does not record the folder of its libraries, as Linux and macOS modules do
            libraries = sorted(built.parent.glob("*.dll"))
            missing = [name for name in WINDOWS_LIBRARIES if not (built.parent / name).is_file()]
            if missing:
                raise SystemExit(
                    f"error: {', '.join(missing)} not found in {built.parent}. An installed copy of {built.name} needs "
                    'the DLLs of llama.cpp beside it: run "pip install -e ." to use this folder itself, install a wheel '
                    "from the releases page, or first copy all DLLs from the bin folder of the llama.cpp build there."
                )
        target = Path(self.get_ext_fullpath(ext.name))
        target.parent.mkdir(parents=True, exist_ok=True)
        for file in (built, *libraries):
            shutil.copy2(file, target.parent)


setup(ext_modules=[Extension("memkernel._native", sources=[])], cmdclass={"build_ext": CopyNative})
