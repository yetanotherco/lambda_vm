#!/usr/bin/env bash
# Builds out/liblambda_accel.a (the C ABI of include/zkvm_accelerators.h,
# zkvm_evm.h and zkvm_u256_le.h for the C++ guest) and its known-answer tests:
# out/selftest.elf (everything but JUMPDEST), out/selftest_direct.elf (the same with
# LAMBDA_ACCEL_KECCAK_DIRECT) and out/selftest_jumpdest.elf (needs an executor with
# ECALL -23). Run each with `cli execute`; exit code 0 = pass.
#
# Needs: rustup's nightly-2026-02-01 (the Rust guests' toolchain), clang-18
# and ld.lld-18, and the guest sysroot (SYSROOT_DIR, default
# ~/.lambda-vm-sysroot; `make prepare-sysroot SYSROOT_DIR=...` provides it).
#
# The archive expects the guest's runtime (the C++ guest's platform/, or
# selftest/runtime.c here) to provide _start, malloc, calloc (zero-filling), aligned_alloc and the
# memory routines: lambda-vm-syscalls is built with its external-runtime feature.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../.." && pwd)
SYSROOT=${SYSROOT_DIR:-$HOME/.lambda-vm-sysroot}
OUT=${OUT:-$HERE/out}
CLANG=${CLANG:-clang-18}
LLD=${LLD:-ld.lld-18}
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
cp "$HERE/rust/target/$TARGET/release/liblambda_accel.a" "$OUT/liblambda_accel.a"

CFLAGS=(--target=riscv64 -march=rv64im -mabi=lp64 -mcmodel=medany -mno-relax -O2
    -ffreestanding -fno-builtin -fno-strict-aliasing -nostdlib -Wall -Wextra -Werror
    -I "$HERE/include" -I "$SYSROOT/include")
"$CLANG" "${CFLAGS[@]}" -c "$HERE/selftest/runtime.c" -o "$OUT/runtime.o"
# selftest_direct: selftest.c with the header's inline Keccak-256 call.
for t in selftest selftest_jumpdest selftest_direct; do
    src=$t; extra=()
    if [ "$t" = selftest_direct ]; then src=selftest; extra=(-DLAMBDA_ACCEL_KECCAK_DIRECT); fi
    "$CLANG" "${CFLAGS[@]}" "${extra[@]}" -I "$HERE/selftest" -c "$HERE/selftest/$src.c" -o "$OUT/$t.o"
    "$LLD" -static --gc-sections -e _start -o "$OUT/$t.elf" "$OUT/$t.o" "$OUT/runtime.o" "$OUT/liblambda_accel.a"
done
echo "built $OUT/liblambda_accel.a $OUT/selftest.elf $OUT/selftest_jumpdest.elf $OUT/selftest_direct.elf"
