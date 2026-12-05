#!/usr/bin/env python3
"""Build and test CyNNL the way Cyngine compiles it: the engine's pinned Clang 23.1.7, CMake and
Ninja, its toolchain file, its compiler options (CYNNL_CYNGINE_STRICT) and its four build tiers
(Debug, Development, Test, Shipping). See docs/BuildManifest.md.

    python scripts/validate_cyngine.py                          # the four tiers on this host
    python scripts/validate_cyngine.py --wsl                    # (Windows) also on Linux, in WSL
    python scripts/validate_cyngine.py --tiers Test Shipping
    python scripts/validate_cyngine.py --cpu-only               # no Vulkan device: cynnl_core only

The Vulkan suite runs on the first Vulkan device of the machine (CYNNL_VK_DEVICE picks another);
it skips itself when no device exists. CyNNL has no trace macro: CYINSIGHTLIB_ENABLED does not
change it.

The engine must have been prepared on this machine (CyngineCore/Scripts/Setup.ps1): the script
uses its toolchain files and never downloads anything. Exit code 0 only if every tier passed.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIERS = ["Debug", "Development", "Test", "Shipping"]
CMAKE_VERSION = "4.5.1"
SLANG_VERSION = "2026.23.1"


def log(message: str) -> None:
    print(f"[cynnl-cyngine] {message}", flush=True)


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def default_engine() -> Path:
    env = os.environ.get("CYNGINE_ROOT")
    return Path(env) if env else ROOT.parent / "CyngineCore"


def host_tools(engine: Path) -> tuple[Path, Path, Path, str]:
    """cmake, ctest, toolchain file, platform name."""
    if platform.system() == "Windows":
        bin_dir = engine / "Toolchains" / "cmake" / CMAKE_VERSION / "Win64" / "bin"
        cmake, ctest = bin_dir / "cmake.exe", bin_dir / "ctest.exe"
        name = "Win64"
    elif platform.system() == "Linux":
        bin_dir = Path.home() / ".cyngine" / "toolchains" / "cmake" / CMAKE_VERSION / "Linux64" / "bin"
        cmake, ctest = bin_dir / "cmake", bin_dir / "ctest"
        name = "Linux64"
    else:
        raise SystemExit(f"error: Cyngine builds on Windows and Linux only (this is {platform.system()})")
    chain = engine / "Intermediate" / "Build" / "CyngineServer" / name / "Development" / "Generated" / \
        f"toolchain-{name}.cmake"
    for path in (cmake, ctest, chain):
        if not path.exists():
            raise SystemExit(f"error: {path} is missing: prepare the engine first (Scripts/Setup.ps1)")
    return cmake, ctest, chain, name


def run_tier(tier: str, engine: Path, cpu_only: bool) -> None:
    cmake, ctest, chain, name = host_tools(engine)
    build_dir = ROOT / "build" / "cyngine" / f"{name.lower()}-{tier.lower()}"
    cmd = [str(cmake), "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
           f"-DCMAKE_TOOLCHAIN_FILE={chain}",
           # The tier decides optimisation and NDEBUG; the build type only names the configuration.
           f"-DCMAKE_BUILD_TYPE={'Debug' if tier == 'Debug' else 'RelWithDebInfo'}",
           "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
           "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
           "-DCYNNL_BUILD_TESTS=ON", "-DCYNNL_BUILD_BENCHMARKS=ON", "-DCYNNL_INSTALL=OFF",
           f"-DCYNNL_ENABLE_VULKAN={'OFF' if cpu_only else 'ON'}",
           f"-DCYNNL_CYNGINE_TIER={tier}"]
    slangc = slangc_path(engine, name)
    if not cpu_only and slangc is not None:
        cmd.append(f"-DCYNNL_SLANGC_PATH={slangc}")
    run(cmd)
    run([str(cmake), "--build", str(build_dir), "--parallel"])
    run([str(ctest), "--test-dir", str(build_dir), "--output-on-failure"])


def slangc_path(engine: Path, name: str) -> Path | None:
    """The engine's pinned slangc, when it is installed."""
    if name == "Win64":
        path = engine / "Toolchains" / "slang" / SLANG_VERSION / "Win64" / "bin" / "slangc.exe"
    else:
        path = Path.home() / ".cyngine" / "toolchains" / "slang" / SLANG_VERSION / "Linux64" / "bin" / "slangc"
    return path if path.exists() else None


def run_wsl(args: argparse.Namespace) -> None:
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl is None:
        raise SystemExit("error: WSL is not available")
    linux_root = subprocess.run([wsl, "wslpath", "-a", ROOT.as_posix()], capture_output=True, text=True,
                                check=True).stdout.strip()
    linux_engine = subprocess.run([wsl, "wslpath", "-a", args.engine.resolve().as_posix()], capture_output=True,
                                  text=True, check=True).stdout.strip()
    cmd = [wsl, "--cd", linux_root, "--", "python3", "scripts/validate_cyngine.py",
           "--engine", linux_engine, "--tiers", *args.tiers]
    if args.cpu_only:
        cmd.append("--cpu-only")
    run(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and test CyNNL under Cyngine's conditions")
    parser.add_argument("--engine", type=Path, default=default_engine(),
                        help="CyngineCore checkout (default: $CYNGINE_ROOT or ../CyngineCore)")
    parser.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS)
    parser.add_argument("--cpu-only", action="store_true", help="build without Vulkan (cynnl_core only)")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the tiers on Linux in WSL")
    args = parser.parse_args()

    rows: list[tuple[str, bool, float]] = []

    def step(label: str, fn) -> None:
        log(f"=== {label}")
        start = time.monotonic()
        try:
            fn()
            ok = True
        except (subprocess.CalledProcessError, SystemExit) as exc:
            log(f"FAILED: {exc}")
            ok = False
        rows.append((label, ok, time.monotonic() - start))

    for tier in args.tiers:
        step(f"{platform.system()} {tier}", lambda t=tier: run_tier(t, args.engine, args.cpu_only))
    if args.wsl and platform.system() == "Windows":
        step("Linux (WSL), every requested tier", lambda: run_wsl(args))

    print("\n" + "=" * 70)
    for label, ok, seconds in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {label:<48} {seconds:7.1f}s")
    print("=" * 70)
    all_ok = all(ok for _, ok, _ in rows)
    print("CYNGINE VALIDATION " + ("PASSED" if all_ok else "FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
