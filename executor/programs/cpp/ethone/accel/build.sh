#!/usr/bin/env bash
# Builds out/liblambda_accel.a (the C ABI of include/zkvm_accelerators.h and
# include/zkvm_evm.h for the C++ guest) and out/selftest.elf (its known-answer
# test; run it with `cli execute out/selftest.elf`, exit code 0 = pass).
#
# Needs: rustup's nightly-2026-02-01 (the Rust guests' toolchain), clang-18,
# ld.lld-18 and llvm-objcopy-18, and the guest sysroot (SYSROOT_DIR, default
# ~/.lambda-vm-sysroot; `make prepare-sysroot SYSROOT_DIR=...` provides it).
#
# The archive carries the Rust guest runtime (lambda-vm-syscalls). Its symbols
# a C++ runtime also defines are adjusted here:
#   _start                         local: the C++ runtime keeps its own entry;
#   main                           weak reference (that _start's callee);
#   memcpy memmove memset memcmp   weak: the runtime's own strong ones win, else
#                                  these (the COPY accelerator) are used.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../.." && pwd)
SYSROOT=${SYSROOT_DIR:-$HOME/.lambda-vm-sysroot}
OUT=${OUT:-$HERE/out}
CLANG=${CLANG:-clang-18}
LLD=${LLD:-ld.lld-18}
OBJCOPY=${OBJCOPY:-llvm-objcopy-18}
TARGET=riscv64im-lambda-vm-elf

mkdir -p "$OUT"
(
    cd "$HERE/rust"
    CFLAGS_riscv64im_lambda_vm_elf="--target=riscv64 -march=rv64im -mabi=lp64 --sysroot=$SYSROOT" \
        rustup run nightly-2026-02-01 cargo build --release \
        --target "$ROOT/executor/programs/$TARGET.json" \
        -Z build-std=core,alloc,std,compiler_builtins,panic_abort \
        -Z build-std-features=compiler-builtins-mem \
        -Z json-target-spec \
        --lib
)
"$OBJCOPY" \
    --localize-symbol=_start \
    --weaken-symbol=main \
    --weaken-symbol=memcpy --weaken-symbol=memmove --weaken-symbol=memset --weaken-symbol=memcmp \
    "$HERE/rust/target/$TARGET/release/liblambda_accel.a" "$OUT/liblambda_accel.a"

CFLAGS=(--target=riscv64 -march=rv64im -mabi=lp64 -mcmodel=medany -mno-relax -O2
    -ffreestanding -fno-builtin -fno-strict-aliasing -nostdlib -Wall -Wextra -Werror
    -I "$HERE/include" -I "$SYSROOT/include")
"$CLANG" "${CFLAGS[@]}" -I "$HERE/selftest" -c "$HERE/selftest/selftest.c" -o "$OUT/selftest.o"
"$LLD" -static --gc-sections -e _start -o "$OUT/selftest.elf" "$OUT/selftest.o" "$OUT/liblambda_accel.a"
echo "built $OUT/liblambda_accel.a $OUT/selftest.elf"
