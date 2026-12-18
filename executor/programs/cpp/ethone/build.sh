#!/usr/bin/env bash
# Builds the C++ Ethereum block guest (ziskethone's cpp-guest, evmone backend) as an
# RV64IM ELF for LambdaVM.
#
#   build.sh [OUT_ELF]      default OUT_ELF: executor/program_artifacts/cpp/ethone.elf
#
# Sources are fetched at pinned revisions into $ETHONE_WORK (default: ./work next to
# this script, git-ignored) and patched there:
#   - ziskethone (cpp-guest/) at ZISKETHONE_REV, plus patches/ziskethone.patch;
#   - evmone at EVMONE_REV with ziskethone's evmone patch stack (cpp-guest/patches);
#   - intx at INTX_VERSION (the version evmone's Hunter config pins), plus
#     patches/intx.patch.
# The LambdaVM platform layer (startup, runtime, memory routines, accelerator calls)
# is platform/; the accelerator bindings (every precompile family, the U256 division
# ops and JUMPDEST, on the ethrex guest's provider) are accel/. CMakeLists.txt lists
# every compiled file.
#
# Needs clang-18 + ld.lld-18 (CLANG, CLANGXX), cmake >= 3.22, git, curl, the Rust guest
# toolchain (nightly-2026-02-01 with rust-src, as the Rust guests), and the
# LambdaVM sysroot (SYSROOT_DIR, `make prepare-sysroot`) for the newlib C and GNU
# libstdc++ headers. Only headers are used: the guest links no libc or libstdc++.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${1:-$REPO/executor/program_artifacts/cpp/ethone.elf}
WORK=${ETHONE_WORK:-$HERE/work}
SYSROOT_DIR=${SYSROOT_DIR:-/opt/lambda-vm-sysroot}
CLANG=${CLANG:-clang-18}
CLANGXX=${CLANGXX:-clang++-18}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 8)}

ZISKETHONE_URL=https://github.com/0xPolygonHermez/ziskethone.git
ZISKETHONE_REV=d5c2900dfb762c9640093c75007021940a9dbe02
EVMONE_URL=https://github.com/ethereum/evmone.git
EVMONE_REV=v0.24.0
EVMONE_COMMIT=2a4decd05b7e088b2da0e1f1924f8968e14e3586
INTX_VERSION=0.15.0
INTX_SHA256=7db5d37ae5e9c3787a12c27e53a28be840a35ee51101c3ac15412ce259191600

mkdir -p "$WORK"

# --- ziskethone ---------------------------------------------------------------
ZE=$WORK/ziskethone
if [ ! -d "$ZE/.git" ]; then
    git clone -q --filter=blob:none --no-checkout "$ZISKETHONE_URL" "$ZE"
fi
git -C "$ZE" cat-file -e "$ZISKETHONE_REV^{commit}" 2>/dev/null || git -C "$ZE" fetch -q origin
# Reset to the pinned tree on every run, so an edited patch takes effect.
git -C "$ZE" checkout -q --force --detach "$ZISKETHONE_REV"
git -C "$ZE" clean -qfd cpp-guest
git -C "$ZE" apply "$HERE/patches/ziskethone.patch"

# --- evmone + ziskethone's evmone patches -----------------------------------
EV=$WORK/evmone
if [ ! -d "$EV/.git" ]; then
    git clone -q --depth 1 -b "$EVMONE_REV" "$EVMONE_URL" "$EV"
fi
[ "$(git -C "$EV" rev-parse HEAD)" = "$EVMONE_COMMIT" ] || { echo "evmone is not at $EVMONE_COMMIT" >&2; exit 1; }
git -C "$EV" checkout -q --force HEAD -- .
git -C "$EV" clean -qfd lib include test/state
for p in "$ZE"/cpp-guest/patches/[0-9][0-9]-evmone-*.patch; do
    git -C "$EV" apply "$p"
done

# --- intx (header-only) --------------------------------------------------------
IX=$WORK/intx-$INTX_VERSION
if [ ! -f "$WORK/intx.tar.gz" ]; then
    curl -fsSL "https://github.com/chfast/intx/archive/v$INTX_VERSION.tar.gz" -o "$WORK/intx.tar.gz.part"
    mv "$WORK/intx.tar.gz.part" "$WORK/intx.tar.gz"
fi
echo "$INTX_SHA256  $WORK/intx.tar.gz" | sha256sum -c - >/dev/null
# (Re)extract and patch when the patch changed, so an edited patch takes effect.
stamp="$IX/.patched-$(sha256sum "$HERE/patches/intx.patch" | cut -c1-16)"
if [ ! -f "$stamp" ]; then
    mkdir -p "$IX"
    tar -xzf "$WORK/intx.tar.gz" -C "$IX" --strip-components=1
    patch -s -d "$IX" -p1 < "$HERE/patches/intx.patch"
    touch "$stamp"
fi

# --- the accelerator bindings (accel/, liblambda_accel.a) ------------------------
ACCEL_TARGET=$WORK/accel-target
(
    cd "$HERE/accel/rust"
    CARGO_TARGET_DIR=$ACCEL_TARGET \
    CFLAGS_riscv64im_lambda_vm_elf="--target=riscv64 -march=rv64im -mabi=lp64 --sysroot=$SYSROOT_DIR" \
    rustup run nightly-2026-02-01 cargo build --release --locked --lib \
        --target "$REPO/executor/programs/riscv64im-lambda-vm-elf.json" \
        -Z build-std=core,alloc,std,compiler_builtins,panic_abort \
        -Z build-std-features=compiler-builtins-mem \
        -Z json-target-spec
)
ACCEL_LIB=$ACCEL_TARGET/riscv64im-lambda-vm-elf/release/liblambda_accel.a

# --- build ---------------------------------------------------------------------
BUILD=${ETHONE_BUILD:-$WORK/build}
cmake -S "$HERE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$HERE/toolchain.cmake" \
    -DCMAKE_C_COMPILER="$CLANG" -DCMAKE_CXX_COMPILER="$CLANGXX" -DCMAKE_ASM_COMPILER="$CLANG" \
    -DETHONE_SYSROOT="$SYSROOT_DIR" -DZISKETHONE_SRC="$ZE/cpp-guest" \
    -DEVMONE_SRC="$EV" -DINTX_INCLUDE="$IX/include" -DETHONE_ACCEL_LIB="$ACCEL_LIB" \
    ${ETHONE_OPT:+-DETHONE_OPT="$ETHONE_OPT"} >/dev/null
cmake --build "$BUILD" -j "$JOBS"
mkdir -p "$(dirname "$OUT")"
cp "$BUILD/ethone.elf" "$OUT"
echo "built $OUT"
