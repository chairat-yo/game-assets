#!/bin/bash
# builds kern.dll with the Visual Studio linker (Git Bash has its own, unrelated, link.exe)
cd "$(dirname "$0")"
V=$(ls -d "/c/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/"*/lib/arm64/msvcrt.lib 2>/dev/null | tail -1); V=${V%/lib/arm64/msvcrt.lib}
K=$(ls -d "/c/Program Files (x86)/Windows Kits/10/Lib/"*/um/arm64/kernel32.lib | tail -1); K=${K%/um/arm64/kernel32.lib}
L=$(ls "$V"/bin/Host?rm64/arm64/link.exe | tail -1)
export CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER="$(cygpath -w "$L")"
export LIB="$(cygpath -w "$V/lib/arm64");$(cygpath -w "$K/um/arm64");$(cygpath -w "$K/ucrt/arm64")"
RUSTFLAGS="-C target-cpu=native" cargo build --release --offline "$@" 2>&1 | grep -E "^(error|warning: unused)|-->|Finished|LNK" | cut -c1-300 | head -40
