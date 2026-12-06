"""Build script compiling native C11 libminbit into a Python-version-independent wheel.

Because the Python bindings communicate exclusively through the stable pure-C11 ABI
(include/minbit.h) via ctypes, a single compiled shared library produces a universal
`py3-none-<platform>` wheel compatible with Python 3.9+ and PyPy.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover
    _bdist_wheel = None

ROOT = Path(__file__).resolve().parent


def _shared_lib_filename() -> str:
    sysname = platform.system()
    if sysname == "Darwin":
        return "libminbit.dylib"
    if sysname == "Windows":
        return "minbit.dll"
    return "libminbit.so"


def _compile_native_lib(dest_file: Path) -> None:
    dest_file = dest_file.resolve()
    dest_file.parent.mkdir(parents=True, exist_ok=True)

    prebuilt = os.environ.get("MINBIT_PREBUILT_LIB")
    if prebuilt:
        src = Path(prebuilt)
        if not src.is_file():
            raise FileNotFoundError(f"MINBIT_PREBUILT_LIB not found: {src}")
        shutil.copy2(src, dest_file)
        return

    src_cpp = ROOT / "src" / "c_api.cpp"
    inc_dir = ROOT / "include"
    src_dir = ROOT / "src"
    if not src_cpp.is_file():
        raise FileNotFoundError(f"Missing C++ source file: {src_cpp}")

    sysname = platform.system()
    portable = os.environ.get("MINBIT_PORTABLE", "1") != "0"

    if sysname == "Windows":
        cl = shutil.which("cl")
        if cl:
            # Self-contained /MT static CRT DLL — zero external vcruntime dependency!
            cmd = [
                cl,
                "/nologo",
                "/O2",
                "/std:c++20",
                "/EHsc",
                "/MT",
                "/LD",
                "/DNDEBUG",
                "/DMINBIT_BUILDING_SHARED",
                "/D_CRT_SECURE_NO_WARNINGS",
                f"/I{inc_dir}",
                f"/I{src_dir}",
                str(src_cpp),
                f"/Fe:{dest_file}",
            ]
            if not portable:
                cmd.append("/arch:AVX2")
            subprocess.run(cmd, check=True, cwd=str(dest_file.parent))
            # Remove transient MSVC .obj/.exp/.lib build artifacts inside _lib/
            for ext in (".obj", ".exp", ".lib"):
                p = dest_file.with_suffix(ext)
                if p.exists():
                    p.unlink()
            obj = dest_file.parent / "c_api.obj"
            if obj.exists():
                obj.unlink()
            if not dest_file.is_file():
                raise RuntimeError(f"MSVC build did not produce expected DLL: {dest_file}")
            return
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError("No C++20 compiler found on Windows (MSVC cl.exe, g++, or clang++).")
        cmd = [
            cxx, "-std=c++20", "-O3", "-shared", "-DNDEBUG", "-DMINBIT_BUILDING_SHARED",
            "-static-libgcc", "-static-libstdc++", "-pthread",
            f"-I{inc_dir}", f"-I{src_dir}", str(src_cpp), "-o", str(dest_file),
        ]
        subprocess.run(cmd, check=True)
        return

    cxx = os.environ.get("CXX") or ("clang++" if sysname == "Darwin" else (shutil.which("g++") or shutil.which("clang++")))
    if not cxx:
        raise RuntimeError("No C++20 compiler found (set CXX or install clang++/g++).")

    cmd = [
        cxx,
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-fvisibility=hidden",
        "-fvisibility-inlines-hidden",
        "-pthread",
        "-DNDEBUG",
        "-DMINBIT_BUILDING_SHARED",
        f"-I{inc_dir}",
        f"-I{src_dir}",
        str(src_cpp),
    ]

    if sysname == "Darwin":
        arch = os.environ.get("MINBIT_MACOS_ARCH")
        min_ver = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if arch:
            cmd.extend(["-arch", arch])
        if not min_ver:
            min_ver = "11.0" if (arch == "arm64" or (not arch and platform.machine() == "arm64")) else "10.15"
        cmd.append(f"-mmacosx-version-min={min_ver}")
        if not portable and not arch:
            cmd.append("-mcpu=native" if platform.machine() == "arm64" else "-march=native")
        cmd.extend(["-dynamiclib", "-install_name", "@loader_path/libminbit.dylib", "-o", str(dest_file)])
    else:
        if not portable:
            cmd.append("-march=native")
        cmd.extend(["-shared", "-Wl,-soname,libminbit.so.3"])
        if os.environ.get("MINBIT_STATIC_LIBSTDCPP", "1") != "0":
            cmd.extend(["-static-libstdc++", "-static-libgcc"])
        cmd.extend(["-o", str(dest_file)])

    subprocess.run(cmd, check=True)


class BuildPyWithNative(_build_py):
    def run(self) -> None:
        super().run()
        out_lib = Path(self.build_lib) / "minbit" / "_lib" / _shared_lib_filename()
        _compile_native_lib(out_lib)


cmdclass: dict[str, type] = {"build_py": BuildPyWithNative}

if _bdist_wheel is not None:
    class BDistWheelPureCABI(_bdist_wheel):
        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _py, _abi, plat = super().get_tag()
            override_plat = os.environ.get("MINBIT_WHEEL_PLAT")
            if override_plat:
                plat = override_plat
            elif platform.system() == "Darwin":
                arch = os.environ.get("MINBIT_MACOS_ARCH") or platform.machine()
                if arch == "arm64":
                    plat = "macosx_11_0_arm64"
                elif arch == "x86_64":
                    plat = "macosx_10_15_x86_64"
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = BDistWheelPureCABI


setup(cmdclass=cmdclass)
